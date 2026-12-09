from __future__ import annotations

import json
import tempfile
import unittest
from unittest.mock import patch
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from experiments.temporal_campaign.data import CampaignWindowDataset
from experiments.temporal_campaign.losses import LossConfig, campaign_loss, central_weights, overlap_consistency
from experiments.temporal_campaign.training import train_campaign
from experiments.temporal_campaign.models import build_campaign_model
from field_converter.training.config import InputConfig
from field_converter.training.features import feature_schema, infer_input_dim
from field_converter.training.samplers import SequenceBatchSampler
from field_converter.training.tcn.window_dataset import NormalizedWindowDataset
from field_converter.utils.normalization import TorchNormalizationStats


def stats_fixture() -> TorchNormalizationStats:
    return TorchNormalizationStats(mean_sam3d_rel=torch.zeros(25, 3), std_sam3d_rel=torch.ones(25, 3),
        mean_root=torch.tensor([0., 0., 5.]), std_root=torch.tensor([2., 1., 8.]),
        mean_ground_intersection=torch.zeros(3), std_ground_intersection=torch.ones(3),
        mean_C=torch.tensor([5., 6., 7.]), std_C=torch.tensor([2., 3., 4.]))


def batch_fixture(length: int = 5) -> dict[str, torch.Tensor]:
    return {"root_gt": torch.zeros(1, length, 3), "valid_mask": torch.ones(1, length, dtype=torch.bool),
        "frame_indices": torch.arange(length)[None], "reset_mask": torch.zeros(1, length, dtype=torch.bool),
        "timestamps_s": torch.arange(length, dtype=torch.float64)[None] * .1,
        "R": torch.eye(3).expand(1, length, 3, 3).clone(), "t": torch.zeros(1, length, 3)}


def write_fixture(root: Path, cfg: InputConfig, length: int = 35, discontinuities: bool = True) -> None:
    rng = np.random.default_rng(4)
    payload = {field.key: rng.normal(size=((1, length) if field.per_person else (length,)) + field.shape).astype(np.float32)
               for field in feature_schema(cfg) if field.key != "root_init_norm"}
    payload.update(valid_mask=np.ones((1, length), bool), valid_joints=np.ones((1, length, 25), bool),
        K=np.broadcast_to(np.diag([1000., 1000., 1.]), (length, 3, 3)).copy(),
        R=np.broadcast_to(np.eye(3), (length, 3, 3)).copy(), t=np.zeros((length, 3), np.float32),
        k=np.zeros((length, 2), np.float32), Y_root_cam_gt=np.full((1, length, 3), .1, np.float32),
        boxes_xyxy=np.broadcast_to([20., 20., 50., 100.], (1, length, 4)).copy(), image_size=np.array([1920., 1080.]),
        Y_cam_gt=np.zeros((1, length, 25, 3), np.float32), Y_2d_gt=np.zeros((1, length, 25, 2), np.float32),
        timestamps_s=np.arange(length) * .02, reset_mask=np.zeros(length, bool))
    payload["Y_cam_gt"][..., 2] = 5
    if discontinuities:
        payload["reset_mask"][15] = True
        payload["valid_mask"][0, 8] = False
    split_map = {"train": ["trainseq"], "valid": ["validseq"], "test": ["never_opened"]}
    root.mkdir(parents=True, exist_ok=True)
    (root / "split.json").write_text(json.dumps(split_map), encoding="utf-8")
    for split in ("train", "valid"):
        (root / split).mkdir()
        np.savez(root / split / f"{split}seq.npz", **payload)


def dataset_fixture(root: Path, split: str, cfg: InputConfig, **changes) -> CampaignWindowDataset:
    options = dict(data_dir=root, split=split, input_config=cfg, stats=stats_fixture(), prediction_mode="absolute",
        window_size=9, stride=4, min_valid_ratio=0., filter_by_min_valid_ratio=False, pad_mode="zero", seed=3)
    options.update(changes)
    return CampaignWindowDataset(**options)


class PhysicalLossTests(unittest.TestCase):
    def test_auxiliary_losses_select_invalid_joints_before_projection(self):
        batch = batch_fixture(3)
        batch.update(x3d_sam_norm=torch.zeros(1, 3, 25, 3), valid_joints=torch.ones(1, 3, 25, dtype=torch.bool),
            K=torch.eye(3).expand(1, 3, 3, 3).clone(), k=torch.zeros(1, 3, 2),
            Y_cam_gt=torch.ones(1, 3, 25, 3), Y_2d_gt=torch.ones(1, 3, 25, 2))
        batch["Y_cam_gt"][0, 0, 0] = float("nan")
        batch["Y_2d_gt"][0, 0, 0] = float("nan")
        prediction = torch.zeros(1, 3, 3)
        prediction[0, 1, 2] = -1  # Negative-depth joints must never enter division.
        prediction.requires_grad_()
        losses = campaign_loss(prediction, batch, stats_fixture(), LossConfig(cam3d=.01, reprojection=.01))
        losses["total"].backward()
        self.assertTrue(torch.isfinite(prediction.grad).all())
        self.assertTrue(torch.isfinite(losses["total"]))

    def test_position_is_isotropic_in_metres_despite_anisotropic_stats(self):
        stats, batch = stats_fixture(), batch_fixture()
        physical = LossConfig(position="physical")
        errors = []
        for axis in range(3):
            prediction = torch.zeros_like(batch["root_gt"])
            prediction[..., axis] = .1 / stats.std_root[axis]
            errors.append(campaign_loss(prediction, batch, stats, physical)["position"].item())
        np.testing.assert_allclose(errors, [.5, .5, .5], atol=1e-6)
        normalized = [campaign_loss(torch.eye(3)[axis].expand(1, 5, 3) * .1 / stats.std_root[axis],
                                   batch, stats, LossConfig())["position"].item() for axis in range(3)]
        self.assertGreater(normalized[1], normalized[2] * 50)

    def test_world_motion_does_not_penalize_camera_motion_or_constant_offset(self):
        batch, stats = batch_fixture(), stats_fixture()
        angle = torch.arange(5) * .5
        batch["R"][0, :, 0, 0] = angle.cos(); batch["R"][0, :, 0, 1] = -angle.sin()
        batch["R"][0, :, 1, 0] = angle.sin(); batch["R"][0, :, 1, 1] = angle.cos()
        batch["t"][0, :, 0] = torch.arange(5) * 10
        gt_cam = batch["t"].clone()
        world_pred = torch.tensor([1., 0., 0.]).expand(1, 5, 3)
        pred_cam = torch.einsum("btj,btkj->btk", world_pred, batch["R"]) + batch["t"]
        batch["root_gt"] = (gt_cam - stats.mean_root) / stats.std_root
        prediction = (pred_cam - stats.mean_root) / stats.std_root
        losses = campaign_loss(prediction, batch, stats, LossConfig(position="physical", velocity=1, acceleration=1))
        self.assertLess(losses["velocity"].item(), 1e-9)
        self.assertLess(losses["acceleration"].item(), 1e-9)

    def test_irregular_time_acceleration_and_velocity_scaling(self):
        stats, batch = stats_fixture(), batch_fixture(4)
        times = torch.tensor([0., .1, .35, .5], dtype=torch.float64)
        batch["timestamps_s"] = times[None]
        pred = torch.zeros(1, 4, 3)
        pred[0, :, 0] = times.float().square() / stats.std_root[0]
        loss = campaign_loss(pred, batch, stats, LossConfig(acceleration=1))
        self.assertAlmostEqual(loss["acceleration"].item(), .02, places=6)
        pred[0, :, 0] = times.float() * .1 / stats.std_root[0]
        slow = campaign_loss(pred, batch, stats, LossConfig(velocity=1))["velocity"]
        batch["timestamps_s"] /= 2
        fast = campaign_loss(pred, batch, stats, LossConfig(velocity=1))["velocity"]
        self.assertAlmostEqual(fast.item() / slow.item(), 4., places=5)

    def test_motion_masks_resets_absences_nonadjacent_indices_and_nans(self):
        stats, batch = stats_fixture(), batch_fixture(5)
        prediction = torch.zeros(1, 5, 3)
        prediction[:, 2:] = 100
        prediction.requires_grad_()
        batch["reset_mask"][:, 2] = True
        loss = campaign_loss(prediction, batch, stats, LossConfig(velocity=1, acceleration=1))
        self.assertEqual(loss["velocity"].item(), 0)
        self.assertEqual(loss["acceleration"].item(), 0)
        batch["reset_mask"].zero_()
        batch["valid_mask"][:, 1:3] = False
        batch["root_gt"][:, 1:3] = float("nan")
        masked = campaign_loss(prediction, batch, stats, LossConfig(position="physical", velocity=1, acceleration=1))
        self.assertEqual(masked["velocity"].item(), 0)
        masked["total"].backward()
        self.assertTrue(torch.isfinite(prediction.grad).all())
        batch["valid_mask"].fill_(True); batch["root_gt"].zero_()
        batch["frame_indices"] = torch.tensor([[0, 1, 5, 6, 7]])
        self.assertEqual(campaign_loss(prediction, batch, stats, LossConfig(velocity=1))["velocity"].item(), 0)

    def test_central_edges_and_global_overlap_matching(self):
        ref = torch.zeros(1, 41, 3)
        weights = central_weights(41, LossConfig(central_frames=9), ref)
        self.assertEqual(int((weights == 1).sum()), 9)
        self.assertTrue((weights > 0).all())
        batch = batch_fixture(3)
        batch.update(pair_frame_indices=torch.tensor([[2, 3, 4]]), pair_valid_mask=torch.ones(1, 3, dtype=torch.bool),
                     pair_is_distinct=torch.tensor([True]))
        pred = torch.tensor([[[100., 0., 0.], [200., 0., 0.], [2., 0., 0.]]], requires_grad=True)
        pair = torch.tensor([[[2., 0., 0.], [300., 0., 0.], [400., 0., 0.]]], requires_grad=True)
        self.assertEqual(overlap_consistency(pred, pair, batch, LossConfig()).item(), 0)
        changed = pair + torch.tensor([[[.1, 0, 0], [0., 0, 0], [0., 0, 0]]])
        loss = overlap_consistency(pred, changed, batch, LossConfig())
        self.assertAlmostEqual(loss.item(), .5, places=5)
        loss.backward()
        self.assertGreater(pred.grad[0, 2, 0].abs().item(), 0)
        self.assertEqual(pred.grad[0, 0, 0].abs().item(), 0)


class WindowCampaignTests(unittest.TestCase):
    def test_active_bbox_filters_remove_small_boxes_and_zero_context_features(self):
        cfg = InputConfig()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "data"; write_fixture(root, cfg, discontinuities=False)
            path = root / "train" / "trainseq.npz"
            with np.load(path) as z:
                payload = {key: z[key].copy() for key in z.files}
            payload["boxes_xyxy"][0, 4] = [20., 20., 21., 100.]
            np.savez(path, **payload)
            ds = dataset_fixture(root, "train", cfg, min_bbox_width_px=10., min_bbox_height_px=20.)
            covered = set()
            for sample in ds:
                covered.update(sample["frame_indices"][sample["valid_mask"]].tolist())
                self.assertEqual(sample["x"][~sample["valid_mask"]].abs().sum().item(), 0)
            self.assertEqual(covered, set(range(35)) - {4})

    def test_phase_coverage_reset_boundaries_and_baseline_feature_identity(self):
        cfg = InputConfig()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "data"; write_fixture(root, cfg)
            fixed = dataset_fixture(root, "train", cfg)
            timeline = root / "timeline"; timeline.mkdir()
            np.savez(timeline / "trainseq.npz", timestamps_s=np.arange(35) * .02)
            old = NormalizedWindowDataset(data_dir=root, split="train", input_config=cfg, prediction_mode="absolute",
                window_size=9, stride=4, min_valid_ratio=0, filter_by_min_valid_ratio=False, pad_mode="zero", timeline_dir=timeline)
            np.testing.assert_array_equal(fixed.index, old.index)
            for i in range(len(fixed)):
                torch.testing.assert_close(fixed[i]["x"], old[i]["x"])
            phased = dataset_fixture(root, "train", cfg, random_phase=True, paired_windows=True)
            phased.set_epoch(1); initial = phased.index.copy()
            phased.set_epoch(1); np.testing.assert_array_equal(initial, phased.index)
            phased.set_epoch(2); self.assertFalse(np.array_equal(initial, phased.index))
            covered = set()
            for sample in phased:
                frames = sample["frame_indices"][sample["valid_mask"]].numpy()
                covered.update(frames.tolist())
                self.assertFalse((frames < 15).any() and (frames >= 15).any())
                self.assertIn("pair_x", sample)
            self.assertEqual(covered, set(range(35)) - {8})

    def test_input_observation_mask_independent_of_gt_and_camera_scale(self):
        cfg = InputConfig()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "data"; write_fixture(root, cfg, discontinuities=False)
            path = root / "train" / "trainseq.npz"
            with np.load(path) as z:
                payload = {key: z[key].copy() for key in z.files}
            payload["valid_joints"][0, 0] = False
            payload["skel_3d_sam3dbody_from_bbox_gt"][0, 0, 3] = np.nan
            payload["cam_feat_boosted_clean"][:, 6:9] = 1
            np.savez(path, **payload)
            ds = dataset_fixture(root, "train", cfg, observed_joint_mask=True, camera_center_mode="physical")
            sample = ds[0]
            offsets, offset = {}, 0
            for field in feature_schema(cfg):
                offsets[field.key] = offset; offset += field.dimension
            mask_offset = offsets["valid_joints"]
            self.assertEqual(sample["x"][0, mask_offset:mask_offset + 25].sum().item(), 24)
            self.assertFalse(sample["valid_joints"][0].any())
            center_offset = offsets["cam_feat_boosted_clean"] + 6
            np.testing.assert_allclose(sample["x"][0, center_offset:center_offset + 3], np.array([7., 9., 11.]) / [52.5, 34, 10], rtol=1e-6)
            zero = dataset_fixture(root, "train", cfg, camera_center_mode="zero")[0]
            self.assertEqual(zero["x"][0, center_offset:center_offset + 3].abs().sum().item(), 0)

    def test_missing_true_timestamps_rejected(self):
        cfg = InputConfig()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "data"; write_fixture(root, cfg)
            path = root / "train" / "trainseq.npz"
            with np.load(path) as z:
                payload = {key: z[key].copy() for key in z.files if key != "timestamps_s"}
            np.savez(path, **payload)
            with self.assertRaisesRegex(ValueError, "No real timestamps"):
                dataset_fixture(root, "train", cfg)

    def test_cpu_training_random_phase_pairs_and_frame_pretraining_without_test_reads(self):
        torch.manual_seed(9)
        cfg = InputConfig()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "data"; write_fixture(root, cfg, length=19, discontinuities=False)
            train = dataset_fixture(root, "train", cfg, random_phase=True, paired_windows=True)
            valid = dataset_fixture(root, "valid", cfg)
            sampler = SequenceBatchSampler(train.index[:, 0], batch_size=3, seed=7)
            train_loader = DataLoader(train, batch_sampler=sampler)
            valid_loader = DataLoader(valid, batch_size=3)
            model = nn.Sequential(nn.Linear(infer_input_dim(cfg), 8), nn.Tanh(), nn.Linear(8, 3))
            config = {"training": {"epochs": 2, "early_stopping_patience": 2}, "optimizer": {"lr": .001},
                      "loss": asdict(LossConfig(position="physical", velocity=.05, acceleration=.01, consistency=.01))}
            out = Path(tmp) / "run"
            state = train_campaign(model=model, train_loader=train_loader, valid_loader=valid_loader,
                stats=stats_fixture(), config=config, out_dir=out, device="cpu", prediction_mode="absolute",
                checkpoint_metadata={"input_dim": infer_input_dim(cfg), "model_parameters": {"hidden_dims": [8]}})
            self.assertEqual(state["last_epoch"], 2)
            self.assertTrue(np.isfinite(state["best_root_error_mean_m"]))
            checkpoint = torch.load(out / "best.pt", weights_only=True)
            self.assertEqual(checkpoint["input_dim"], infer_input_dim(cfg))
            self.assertEqual(checkpoint["prediction_mode"], "absolute")
            self.assertFalse((root / "test").exists())
            train_frame = dataset_fixture(root, "train", cfg, window_size=1, stride=1)
            valid_frame = dataset_fixture(root, "valid", cfg, window_size=1, stride=1)
            frame_model = nn.Linear(infer_input_dim(cfg), 3)
            frame = train_campaign(model=frame_model, train_loader=DataLoader(train_frame, batch_size=8),
                valid_loader=DataLoader(valid_frame, batch_size=8), stats=stats_fixture(), config={"training": {"epochs": 1}},
                out_dir=Path(tmp) / "frame", device="cpu", prediction_mode="absolute")
            self.assertEqual(frame["last_epoch"], 1)

    def test_epoch_resume_and_safe_frame_checkpoint_transfer(self):
        cfg = InputConfig()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "data"; write_fixture(root, cfg, length=11, discontinuities=False)
            train, valid = dataset_fixture(root, "train", cfg), dataset_fixture(root, "valid", cfg)
            loaders = [DataLoader(ds, batch_size=4) for ds in (train, valid)]
            config = {"training": {"epochs": 2, "remaining_duration_seconds": 100}, "optimizer": {"schedule": "warmup_cosine", "warmup_epochs": 1}}
            out = Path(tmp) / "resume"
            from field_converter.evaluation.temporal_evaluator import TemporalEvaluator
            evaluate = TemporalEvaluator.evaluate_split
            calls = 0

            def interrupted(evaluator, **kwargs):
                nonlocal calls
                calls += 1
                if calls == 2:
                    raise InterruptedError("Synthetic second-epoch interruption")
                return evaluate(evaluator, **kwargs)

            model = nn.Linear(infer_input_dim(cfg), 3)
            with patch.object(TemporalEvaluator, "evaluate_split", interrupted):
                with self.assertRaises(InterruptedError):
                    train_campaign(model=model, train_loader=loaders[0], valid_loader=loaders[1], stats=stats_fixture(),
                        config=config, out_dir=out, device="cpu", prediction_mode="absolute")
            checkpoint = torch.load(out / "last.pt", weights_only=True)
            self.assertEqual(checkpoint["epoch"], 1)
            resumed = {**config, "training": {**config["training"], "resume_checkpoint": str(out / "last.pt"), "remaining_duration_seconds": 90}}
            result = train_campaign(model=model, train_loader=loaders[0], valid_loader=loaders[1], stats=stats_fixture(),
                config=resumed, out_dir=out, device="cpu", prediction_mode="absolute")
            self.assertEqual(result["last_epoch"], 2)
            self.assertEqual(len((out / "history.csv").read_text().splitlines()), 3)
            roots = Path(tmp) / "roots"
            for split in ("train", "valid"):
                (roots / split).mkdir(parents=True)
                np.save(roots / split / f"{split}seq.npy", np.zeros((1, 11, 3), np.float32))
            delta_train = dataset_fixture(root, "train", cfg, window_size=1, stride=1, prediction_mode="delta", root_init_dir=roots)
            delta_valid = dataset_fixture(root, "valid", cfg, window_size=1, stride=1, prediction_mode="delta", root_init_dir=roots)
            frame_parameters = {"hidden_dims": [8, 4], "activation": "gelu", "dropout": 0.}
            frame_model = build_campaign_model("mlp", infer_input_dim(cfg), frame_parameters)
            frame_dir = Path(tmp) / "pretrained"
            train_campaign(model=frame_model, train_loader=DataLoader(delta_train, batch_size=6),
                valid_loader=DataLoader(delta_valid, batch_size=6), stats=stats_fixture(), config={"training": {"epochs": 1}},
                out_dir=frame_dir, device="cpu", prediction_mode="delta", checkpoint_metadata={"input_dim": infer_input_dim(cfg),
                    "model_parameters": frame_parameters})
            transferred = build_campaign_model("tcn", infer_input_dim(cfg), {"encoder_hidden_dims": [8],
                "temporal_hidden_dim": 4, "temporal_dilations": [1], "temporal_kernel_size": 3, "head_hidden_dims": [4], "dropout": 0.},
                variant={"frame_pretrained": True}, frame_checkpoint=frame_dir / "best.pt")
            self.assertTrue(hasattr(transferred, "frame_model"))


if __name__ == "__main__":
    unittest.main()
