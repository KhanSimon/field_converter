from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml

from field_converter.ablation.common import PROJECT_ROOT, build_match_split
from field_converter.ablation.generate import generate_campaign
from field_converter.ablation.publication_figures import (
    PredictionSet,
    _cluster_bootstrap_mean,
    _paired_phase_contrast,
    _quantile_edges,
    _root_temporal_error_samples,
)
from field_converter.data_preparation.normalize import Normalizer
from field_converter.training.config import InputConfig


class MatchSplitTests(unittest.TestCase):
    def test_complete_matches_are_held_out(self) -> None:
        sequences = ["A_B_001", "A_B_002", "C_D_001", "E_F_001", "E_F_002"]

        split = build_match_split(sequences, valid_match="C_D", test_match="E_F")

        self.assertEqual(split["train"], ["A_B_001", "A_B_002"])
        self.assertEqual(split["valid"], ["C_D_001"])
        self.assertEqual(split["test"], ["E_F_001", "E_F_002"])
        assigned = split["train"] + split["valid"] + split["test"]
        self.assertCountEqual(assigned, sequences)
        self.assertEqual(len(assigned), len(set(assigned)))

    def test_unassigned_match_is_rejected(self) -> None:
        sequences = ["A_B_001", "C_D_001", "E_F_001"]
        with self.assertRaisesRegex(ValueError, "not assigned"):
            build_match_split(
                sequences,
                valid_match="C_D",
                test_match="E_F",
                train_matches=[],
            )


class CampaignGenerationTests(unittest.TestCase):
    def test_default_campaign_has_frozen_unique_design(self) -> None:
        source = yaml.safe_load((PROJECT_ROOT / "configs/ablation/unseen_match_v1.yaml").read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source_data = root / "source_data"
            source_features = source_data / "features"
            source_features.mkdir(parents=True)
            source_sequences = ["ARG_CRO_001", "BRA_KOR_001", "ENG_FRA_001", "CRO_MOR_001"]
            (source_data / "sequences_gt.txt").write_text("\n".join(source_sequences) + "\n", encoding="utf-8")
            for sequence in source_sequences:
                (source_features / f"{sequence}.npz").touch()
            source["data_dir"] = str(source_data)
            source["output_root"] = str(root / "outputs")
            source["data_output_root"] = str(root / "data")
            source["base_configs"] = {
                key: str(PROJECT_ROOT / value) for key, value in source["base_configs"].items()
            }
            manifest_path = root / "campaign.yaml"
            manifest_path.write_text(yaml.safe_dump(source, sort_keys=False), encoding="utf-8")

            plan = generate_campaign(manifest_path)

            self.assertEqual(plan["num_runs"], 26)
            self.assertEqual(len({run["run_name"] for run in plan["runs"]}), 26)
            self.assertLess(plan["expected_gpu_hours"], 120.0)

            mlp_absolute = plan["runs"][-1]
            self.assertEqual(mlp_absolute["index"], 25)
            self.assertEqual(mlp_absolute["run_name"], "primary_mlp_absolute_s1235")
            mlp_absolute_config = yaml.safe_load(
                Path(mlp_absolute["config_path"]).read_text(encoding="utf-8")
            )
            self.assertEqual(mlp_absolute_config["prediction_mode"], "absolute")
            self.assertFalse(mlp_absolute_config["input_config"]["use_root_init_as_input"])

            absolute_with_init = next(
                run
                for run in plan["runs"]
                if run["architecture"] == "tcn" and run["variant"] == "absolute_root_init_input"
            )
            config = yaml.safe_load(Path(absolute_with_init["config_path"]).read_text(encoding="utf-8"))
            self.assertEqual(config["prediction_mode"], "absolute")
            self.assertTrue(config["input_config"]["use_root_init_as_input"])

            transformer_short = next(
                run
                for run in plan["runs"]
                if run["architecture"] == "transformer" and run["variant"] == "window_41"
            )
            short_config = yaml.safe_load(Path(transformer_short["config_path"]).read_text(encoding="utf-8"))
            self.assertEqual(short_config["dataset"]["window_size"], 41)
            self.assertEqual(short_config["model"]["max_window_size"], 41)

            valid_mask_runs = [run for run in plan["runs"] if run["variant"] == "valid_joints_toggle"]
            self.assertEqual({run["architecture"] for run in valid_mask_runs}, {"tcn", "transformer"})

            persisted = json.loads((root / "outputs" / source["campaign_name"] / "plan.json").read_text())
            self.assertEqual(persisted["manifest_hash"], plan["manifest_hash"])

    def test_root_init_alone_is_a_valid_input_source(self) -> None:
        config = InputConfig(
            use_x3d_sam_rel=False,
            use_x2d_img=False,
            use_x2d_box=False,
            use_pitch_points_2d=False,
            use_bbox_feat=False,
            use_cam_feat=False,
            use_ground_intersection=False,
            use_root_init_as_input=True,
            use_valid_joints_as_input=False,
        )
        config.validate()


class ExplicitNormalizationTests(unittest.TestCase):
    @staticmethod
    def _write_sequence(path: Path, root_values: np.ndarray) -> None:
        frames = int(root_values.shape[0])
        rng = np.random.default_rng(7)
        sam3d = rng.normal(size=(1, frames, 25, 3)).astype(np.float32)
        y_rel = rng.normal(size=(1, frames, 25, 3)).astype(np.float32)
        sam2d = np.full((1, frames, 25, 2), [500.0, 400.0], dtype=np.float32)
        camera = np.zeros((frames, 12), dtype=np.float32)
        camera[:, 6:9] = np.arange(frames, dtype=np.float32)[:, None]
        boxes = np.tile(np.array([400.0, 300.0, 600.0, 700.0], dtype=np.float32), (1, frames, 1))
        np.savez_compressed(
            path,
            K=np.tile(np.eye(3, dtype=np.float32), (frames, 1, 1)),
            valid_mask=np.ones((1, frames), dtype=bool),
            valid_joints=np.ones((1, frames, 25), dtype=bool),
            skel_3d_sam3dbody_from_bbox_gt=sam3d,
            skel_2d_sam3dbody_from_bbox_gt=sam2d,
            Y_rel_cam_gt=y_rel,
            Y_root_cam_gt=root_values[None].astype(np.float32),
            ground_intersection=root_values[None].astype(np.float32),
            cam_feat_boosted_clean=camera,
            image_size=np.array([1920, 1080], dtype=np.int64),
            boxes_xyxy=boxes,
        )

    def test_explicit_split_statistics_use_train_only(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            data_dir = Path(temporary)
            features = data_dir / "features"
            features.mkdir()
            sequences = ["TRAIN_001", "VALID_001", "TEST_001"]
            (data_dir / "sequences_gt.txt").write_text("\n".join(sequences) + "\n", encoding="utf-8")
            train_root = np.array([[1.0, 2.0, 3.0], [3.0, 4.0, 5.0]], dtype=np.float32)
            self._write_sequence(features / "TRAIN_001.npz", train_root)
            self._write_sequence(features / "VALID_001.npz", np.full((2, 3), 100.0, dtype=np.float32))
            self._write_sequence(features / "TEST_001.npz", np.full((2, 3), -100.0, dtype=np.float32))

            normalizer = Normalizer(data_dir=data_dir, pelvis_mode="hips_mean")
            stats = normalizer.run_with_split(
                {"train": ["TRAIN_001"], "valid": ["VALID_001"], "test": ["TEST_001"]},
                seed=42,
            )

            np.testing.assert_allclose(stats.mean_root, train_root.mean(axis=0))
            self.assertEqual(stats.train_sequences, ("TRAIN_001",))
            split = json.loads((data_dir / "features_normalized/split.json").read_text(encoding="utf-8"))
            self.assertEqual(split["valid"], ["VALID_001"])
            self.assertEqual(split["test"], ["TEST_001"])


class PublicationStatisticsTests(unittest.TestCase):
    def test_temporal_errors_ignore_nonconsecutive_frames(self) -> None:
        frames = np.array([0, 1, 3, 4, 5], dtype=np.int32)
        predicted = np.zeros((frames.size, 3), dtype=np.float64)
        predicted[:, 0] = np.array([0.0, 1.0, 99.0, 100.0, 101.0])
        zeros = np.zeros_like(predicted)
        order = np.arange(frames.size)
        prediction = PredictionSet(
            run_name="test",
            architecture="mlp",
            variant="full",
            window_size=None,
            sequence_names=("SEQ",),
            sequence_id=np.zeros(frames.size, dtype=np.int32),
            person_idx=np.zeros(frames.size, dtype=np.int32),
            frame_idx=frames,
            sort_order=order,
            canonical_keys=np.column_stack(
                (np.zeros(frames.size), np.zeros(frames.size), frames)
            ),
            root_pred_m=predicted,
            root_gt_m=zeros,
            root_error_m=np.linalg.norm(predicted, axis=1),
            root_world_pred_m=predicted,
            root_world_gt_m=zeros,
        )

        temporal = _root_temporal_error_samples(prediction, fps=25.0)

        velocity, _ = temporal["velocity"]
        acceleration, _ = temporal["acceleration"]
        np.testing.assert_allclose(velocity, np.full(3, 25.0))
        np.testing.assert_allclose(acceleration, np.zeros(1))

    def test_sequence_cluster_bootstrap_is_reproducible(self) -> None:
        values = np.array([1.0, 3.0, 5.0, 7.0])
        clusters = np.array([0, 0, 1, 1])

        result = _cluster_bootstrap_mean(
            values,
            clusters,
            samples=500,
            confidence=0.95,
            seed=42,
        )
        repeated = _cluster_bootstrap_mean(
            values,
            clusters,
            samples=500,
            confidence=0.95,
            seed=42,
        )

        self.assertEqual(result, repeated)
        mean, low, high, frame_count, cluster_count = result
        self.assertEqual(mean, 4.0)
        self.assertLessEqual(low, mean)
        self.assertGreaterEqual(high, mean)
        self.assertEqual(frame_count, 4)
        self.assertEqual(cluster_count, 2)

    def test_airborne_contrast_is_paired_by_sequence(self) -> None:
        values = np.array([1.0, 3.0, 2.0, 6.0])
        clusters = np.array([0, 0, 1, 1])
        ground = np.array([True, False, True, False])
        airborne = ~ground

        estimate, low, high = _paired_phase_contrast(
            values,
            clusters,
            ground,
            airborne,
            samples=500,
            confidence=0.95,
            seed=7,
        )

        self.assertEqual(estimate, 3.0)
        self.assertLessEqual(low, estimate)
        self.assertGreaterEqual(high, estimate)

    def test_quantile_edges_are_strictly_increasing(self) -> None:
        edges = _quantile_edges(np.array([0.0, 0.0, 1.0, 2.0, np.nan]), bins=4)
        self.assertGreaterEqual(edges.size, 2)
        self.assertTrue(np.all(np.diff(edges) > 0.0))


if __name__ == "__main__":
    unittest.main()
