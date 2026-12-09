"""Regressions for the source-key cache, temporal support and mesh placement."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from experiments.ekstraklasa_3d import campaign_sam
from experiments.ekstraklasa_3d.campaign_config import completed_chunk, packet_path
from experiments.ekstraklasa_3d.campaign_recovery import write_packet
from experiments.ekstraklasa_3d.common import claim_cache_entry, read_npz, sha256, write_atomic, write_json, write_npz
from experiments.ekstraklasa_3d.place import project_camera, put_at_root, to_body25
from experiments.ekstraklasa_3d.refining import POSE_2D, POSE_3D, full_support, rts, to_50hz
from experiments.ekstraklasa_3d.sam import predict_frame
from experiments.ekstraklasa_3d.sam_campaign import frame_inputs, open_cache
from experiments.root_refinement.common import cam_to_world, world_to_cam


class EkstraklasaTest(unittest.TestCase):
    def test_batch_keeps_above_22_and_marks_invalid(self):
        class FakeEstimator:
            def predict(self, rgb, bbox, K):
                return [
                    {"bbox": box, "pred_keypoints_2d": np.ones((70,2)),
                     "pred_keypoints_3d": np.ones((70,3)), "shape_params": np.zeros(45),
                     "mhr_model_params": np.ones(204), "expr_params": np.zeros(72),
                     "img_size": np.array([512,512]), "pred_vertices": np.zeros((18439,3))}
                    for box in bbox
                ]
        boxes = np.stack((np.arange(29), np.zeros(29), np.arange(29)+20, np.ones(29)*50), axis=-1).astype(np.float32)
        boxes[8,2] = boxes[8,0]
        result, batch_sizes = predict_frame(FakeEstimator(), np.zeros((4,4,3)), boxes, np.eye(3), 6, False)
        self.assertEqual(sum(batch_sizes), 28)
        self.assertEqual(int(result["pose_valid"].sum()), 28)
        self.assertEqual(result["status"][8], "invalid_bbox")
        self.assertTrue(np.isnan(result["bbox"][8]).all())
        self.assertNotIn("pred_vertices", result)
        np.testing.assert_array_equal(result["bbox"][result["pose_valid"]], boxes[result["pose_valid"]])

    def test_interpolation_stops_at_gap_or_camera_reset(self):
        time = np.arange(7,dtype=float)
        physical = {
            "box": np.broadcast_to(time[None,:,None], (2,7,4)).copy(),
            POSE_2D: np.broadcast_to(time[None,:,None,None], (2,7,25,2)).copy(),
            POSE_3D: np.broadcast_to(time[None,:,None,None], (2,7,25,3)).copy(),
            "K": np.tile(np.eye(3), (7,1,1)), "R": np.tile(np.eye(3), (7,1,1)),
            "t": np.column_stack((time, np.zeros(7),np.ones(7))), "k": np.zeros((7,5)),
        }
        valid = np.ones((2,7), bool)
        valid[0,2] = False
        resets = np.zeros(7,bool)
        resets[4] = True
        resampled, present, cuts = to_50hz(physical, valid, resets)
        np.testing.assert_array_equal(resampled[POSE_3D][:,::2], physical[POSE_3D])
        np.testing.assert_array_equal(resampled["t"][::2], physical["t"])
        self.assertTrue(np.isnan(resampled["box"][0,3]).all())
        self.assertTrue(np.isnan(resampled["box"][:,7]).all())
        self.assertTrue(cuts[8])
        supported = full_support(present, cuts, radius=2)
        self.assertTrue(supported[1,2])
        self.assertFalse(supported[:,8].any())

    def test_rts_stops_across_gap_and_reset(self):
        traj = np.repeat(np.array([[[0],[0],[0],[np.nan],[10],[10],[100],[100]]], dtype=float), 3, axis=-1)
        cuts = np.zeros(8,bool)
        cuts[6] = True
        smoothed = rts(traj, cuts, .3)
        np.testing.assert_allclose(smoothed, traj, atol=1e-10, equal_nan=True)

    def test_camera_world_and_mesh_root(self):
        q = np.diag([1.,-1.,-1.])
        c = np.array([57.58,39.08,0])
        R, t = np.eye(3), np.array([2.,-3.,65.])
        native_ball = np.array([33.5, 65.3, -1.2])
        ball_world = q @ (native_ball-c)
        np.testing.assert_allclose(world_to_cam(ball_world, R@q.T, t+R@c), world_to_cam(native_ball,R,t))
        self.assertAlmostEqual(ball_world[2], 1.2)
        joints = np.arange(70*3).reshape(70,3).astype(float)/100
        body = to_body25(joints)
        hips = body[[9,12]].mean(axis=0)
        np.testing.assert_array_equal(hips, body[8])
        transl = np.array([.6,.7,60.])
        native = joints+transl
        np.testing.assert_allclose(put_at_root(joints, hips, hips+transl), native)
        root = np.array([1.,0.,75.])
        grounded = put_at_root(joints, hips, root)
        world = cam_to_world(grounded, R@q.T, t+R@c)
        np.testing.assert_allclose(np.diff(world,axis=0), np.diff(grounded,axis=0)@R@q.T)
        np.testing.assert_allclose(project_camera(world_to_cam(world,R@q.T,t+R@c), np.eye(3)), project_camera(grounded,np.eye(3)))

    def test_failed_atomic_write_retains_cached_row(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"001000.npz"
            write_npz(path, xyz=np.ones(3))
            def failed(target):
                target.write_bytes(b"partial")
                raise OSError("simulated write failure")
            with self.assertRaises(OSError):
                write_atomic(path, failed)
            np.testing.assert_array_equal(read_npz(path)["xyz"], np.ones(3))
            self.assertEqual(list(path.parent.iterdir()), [path])

    def test_interrupted_claim_can_be_taken_again(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"001000.npz"
            with self.assertRaises(RuntimeError):
                with claim_cache_entry(path) as needs_compute:
                    self.assertTrue(needs_compute)
                    raise RuntimeError("interrupted inference")
            self.assertEqual(list(path.parent.iterdir()), [])
            with claim_cache_entry(path) as needs_compute:
                self.assertTrue(needs_compute)
                write_npz(path, xyz=np.ones(3))
                with claim_cache_entry(path) as competing:
                    self.assertFalse(competing)
            self.assertEqual(list(path.parent.iterdir()), [path])

    def test_campaign_resumes_partial_chunk_after_inference_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cfg = {"output": root, "match_id": "test_match", "half_id": "half_2", "frame_count": 6,
                   "cache_shard_frames": 3, "margin_frames": 45}
            paths = ("predictions/sam_inputs.npz", "configs/sam_files.json", "metrics/video_packet_pts.csv")
            seq = np.arange(6)
            write_npz(root/paths[0], file_name=seq, detection_id=seq, camera_frames=seq,
                      bbox_source=np.tile([0, 0, 20, 20], (6, 1)), K=np.tile(np.eye(3), (6, 1, 1)))
            write_json(root/paths[1], {})
            write_atomic(root/paths[2], lambda p: np.savetxt(p, 40*seq, fmt="%d"))
            write_json(root/"configs/prepared_half2.json", {
                "match_id": cfg["match_id"], "half_id": cfg["half_id"], "frames": 6, "chunk_frames": 3,
                "context_frames": 45, "prepared_sha256": {file: sha256(root/file) for file in paths},
                "observations": 6, "observation_offsets": [0, 3, 6], "source_detection_sha256": "test",
            })
            spec = {"batch_cap": 6}
            cache = open_cache(cfg, spec)
            deployment = {"signature": cache.name, "cap": 6, "spec": spec,
                          "estimate": {"validated_configuration": True}, "mhr_roundtrip": {"passed": True}}
            write_json(root/"configs/deployment_l40s.json", deployment)
            produced = []
            failing = True

            def infer(config, _model, cache_dir, inputs, frame, timestamp, _image, _cap):
                if frame == 4 and failing:
                    raise RuntimeError("simulated GPU inference failure")
                index, boxes, K = frame_inputs(inputs, frame)
                write_packet(packet_path(config, cache_dir, frame), file_name=frame, pts_ms=timestamp,
                             detection_id=index, bbox_source=boxes, sam_K=K.astype(np.float32), status=["ok"])
                produced.append(frame)
                return {"observations": 1, "success": 1}

            with patch.multiple(campaign_sam, setup_cuda=lambda: None, verify_assets=lambda _: None,
                                inference_spec=lambda *_: spec, infer_frame=infer, memory=lambda: {},
                                prepare_estimator=lambda _: (type("Model", (), {"faces": np.eye(3)})(), 0.),
                                frames=lambda _, start, stop, pts: ((f, pts[f], None) for f in range(start, stop))):
                with self.assertRaisesRegex(RuntimeError, "simulated GPU"):
                    campaign_sam.run(cfg)
                self.assertTrue(completed_chunk(cache, 0).is_file())
                self.assertFalse(completed_chunk(cache, 1).is_file())
                failing = False
                self.assertEqual(campaign_sam.run(cfg), 0)
                self.assertEqual(campaign_sam.run(cfg), 0)
            self.assertEqual(produced, seq.tolist())
            self.assertTrue(completed_chunk(cache, 1).is_file())


if __name__ == "__main__":
    unittest.main()
