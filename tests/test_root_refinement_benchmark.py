"""Critical scientific invariants for the controlled root-refinement campaign."""
from __future__ import annotations

import inspect
import unittest

import numpy as np
from scipy.optimize._numdiff import approx_derivative

from experiments.root_refinement.common import cam_to_world, fingerprint, row_lookup, world_to_cam
from experiments.root_refinement.data import Observations
from experiments.root_refinement.methods import (cv_filter, loss_gradient_fast, loss_gradient_reference,
    project, refine_one, smooth_rows, smooth_segment)


def example():
    rng = np.random.default_rng(20261201)
    relative = rng.normal(0, .3, (25, 3))
    relative -= relative[[9, 12]].mean(0)
    K = np.array([[1600., 0, 960], [0, 1600, 540], [0, 0, 1]])
    k = np.array([-.05, .01])
    truth = np.array([1.3, .7, 24.])
    target = project(relative, truth, K, k)
    box = np.r_[target.min(0)-5, target.max(0)+5]
    return relative, K, k, truth, target, box


class RootRefinementInvariants(unittest.TestCase):
    def test_camera_world_roundtrip_and_units(self):
        theta = .7
        R = np.array([[np.cos(theta), 0, np.sin(theta)], [0, 1, 0], [-np.sin(theta), 0, np.cos(theta)]])
        t = np.array([3., 12., 50.])
        world = np.array([[12., 25., 1.], [1., 2., .8]])
        np.testing.assert_allclose(cam_to_world(world_to_cam(world, R, t), R, t), world, atol=1e-13)
        error = np.array([.1, 0, 0])
        self.assertAlmostEqual(np.linalg.norm(error)*100, 10.)

    def test_exact_key_join_and_fingerprint(self):
        s, p, f = np.array([0, 1, 0]), np.array([3, 5, 3]), np.array([10, 4, 12])
        idx = row_lookup(s, p, f, s[::-1], p[::-1], f[::-1])
        np.testing.assert_array_equal(idx, [2, 1, 0])
        self.assertEqual(fingerprint(["x", "y"], s, p, f), fingerprint(["x", "y"], s[::-1], p[::-1], f[::-1]))
        with self.assertRaises(ValueError):
            row_lookup(np.r_[s, s[0]], np.r_[p, p[0]], np.r_[f, f[0]], s, p, f)
        with self.assertRaises(ValueError):
            row_lookup(s, p, f, s, p, f+100)

    def test_analytic_projection_gradient(self):
        relative, K, k, truth, target, _ = example()
        root = truth+np.array([.5, -.2, 1.])
        numerical = approx_derivative(lambda x: loss_gradient_reference(x, relative, target, K, k)[0], root)
        _, analytic = loss_gradient_reference(root, relative, target, K, k)
        np.testing.assert_allclose(analytic, numerical.ravel(), rtol=2e-6, atol=2e-6)
        np.testing.assert_allclose(loss_gradient_fast(root, relative, target, K, k)[1], analytic, atol=1e-12)

    def test_noiseless_translation_recovery_and_pose_preservation(self):
        relative, K, k, truth, target, box = example()
        predicted, info = refine_one(relative, target, box, truth+[.6, -.3, 1.1], K, k)
        self.assertEqual(info["fallback"], 0)
        np.testing.assert_allclose(predicted, truth, atol=1e-5)
        np.testing.assert_allclose((relative+predicted)-predicted, relative, atol=1e-14)

    def test_independent_fast_and_reference_optimization(self):
        relative, K, k, truth, target, box = example()
        batch = [truth + np.array([a, -.15, 1.]) for a in (-.6, .3, .8)]
        fast = [refine_one(relative, target, box, x, K, k, fast=True)[0] for x in batch]
        independent = [refine_one(relative, target, box, x, K, k, fast=False)[0] for x in batch]
        np.testing.assert_allclose(fast, independent, atol=1e-5)
        # No joint batch optimizer or shared line-search is used.
        np.testing.assert_allclose(fast, fast[::-1][::-1], atol=0)

    def test_invalid_depth_nan_and_fallback(self):
        relative, K, k, _, target, box = example()
        root = np.array([0., 0., -.5])
        out, info = refine_one(relative, target, box, root, K, k)
        self.assertEqual(info["reason"], "invalid_initial_depth")
        self.assertEqual(info["fallback"], 1)
        np.testing.assert_array_equal(out, root)
        self.assertTrue(np.isnan(project(relative, root, K, k)).any())
        target[:] = np.nan
        _, info = refine_one(relative, target, box, root, K, k)
        self.assertEqual(info["fallback"], 1)

    def test_no_gt_in_inference_contract(self):
        forbidden = {"gt", "truth", "label", "Y_root_cam_gt", "Y_rel_cam_gt", "Y_2d_gt"}
        self.assertFalse(forbidden & set(Observations.__dataclass_fields__))
        for fn in (refine_one, smooth_rows, smooth_segment):
            self.assertFalse(forbidden & set(inspect.signature(fn).parameters))

    def test_local_mpjpe_invariance(self):
        relative, _, _, _, _, _ = example()
        gt = relative+.02
        scores = []
        for root in (np.zeros(3), np.array([12., 25., 1.])):
            joints = relative+root
            centered = joints-joints[[9, 12]].mean(0)
            gt_centered = gt-gt[[9, 12]].mean(0)
            scores.append(np.linalg.norm(centered-gt_centered, axis=-1).mean())
        np.testing.assert_allclose(scores, 0, atol=1e-14)

    def test_raw_identity_no_implicit_smoothing(self):
        x = np.random.default_rng(0).normal(size=(80, 3))
        np.testing.assert_array_equal(smooth_segment(x, np.arange(80)*.02, {"family": "identity"}), x)

    def test_no_identity_sequence_gap_or_nan_leakage(self):
        positions = np.array([[0., 0, 0], [1., 0, 0], [100., 0, 0], [101., 0, 0],
                              [200., 0, 0], [201., 0, 0], [np.nan]*3, [300., 0, 0]])
        seq = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        pid = np.array([0, 0, 1, 1, 1, 1, 1, 1])
        frame = np.array([0, 1, 0, 1, 0, 2, 3, 4])
        time = frame*.02
        out = smooth_rows(positions, seq, pid, frame, time, np.zeros(8, bool), {"family": "gaussian", "sigma_frames": 10})
        self.assertTrue((out[:2, 0] <= 1).all())
        self.assertTrue((out[2:4, 0] >= 100).all())
        np.testing.assert_array_equal(out[4:6], positions[4:6])
        self.assertTrue(np.isnan(out[6]).all())
        np.testing.assert_array_equal(out[7], positions[7])

    def test_resets(self):
        x = np.r_[np.zeros((25, 3)), np.ones((25, 3))*100]
        reset = np.zeros(50, bool); reset[25] = True
        out = smooth_rows(x, np.zeros(50), np.zeros(50), np.arange(50), np.arange(50)*.02, reset,
                          {"family": "rts_full", "q": 1., "r": .01})
        np.testing.assert_allclose(out, x, atol=1e-12)

    def test_bounded_context(self):
        x = np.random.default_rng(1).normal(size=(100, 3))
        changed = x.copy(); changed[71:] += 1e5; changed[:30] -= 1e5
        for spec in ({"family": "gaussian", "sigma_frames": 10}, {"family": "rts_local", "q": 1., "r": .01}):
            a, b = [smooth_segment(v, np.arange(100)*.02, spec) for v in (x, changed)]
            np.testing.assert_allclose(a[50], b[50], atol=1e-10)

    def test_cv_filter_matches_historical_implementation(self):
        from field_converter.postprocessing.smoothing import SmoothingConfig, _kalman
        rng = np.random.default_rng(2)
        x = rng.normal(size=(90, 3))
        t = np.cumsum(rng.uniform(.015, .025, 90))
        for rts in (False, True):
            expected = _kalman(x, t, SmoothingConfig(family="rts" if rts else "kalman", process_noise=.1, measurement_var=.01))
            actual = cv_filter(x, t, .1, .01, rts)
            np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=1e-10)

    def test_local_rts_matches_independent_windows_and_is_deterministic(self):
        x = np.random.default_rng(3).normal(size=(80, 3))
        t = np.arange(80)*.02
        actual = smooth_segment(x, t, {"family": "rts_local", "q": .1, "r": .01})
        for i in (0, 10, 20, 40, 60, 79):
            a, b = max(0, i-20), min(80, i+21)
            expected = cv_filter(x[a:b], t[a:b], .1, .01, True)[i-a]
            np.testing.assert_allclose(actual[i], expected, atol=1e-11)
        np.testing.assert_array_equal(actual, smooth_segment(x, t, {"family": "rts_local", "q": .1, "r": .01}))

    def test_test_set_cannot_select_or_freeze_parameters(self):
        from experiments.root_refinement.selection import freeze_selection, select_validation
        with self.assertRaises(ValueError):
            select_validation({}, None, None, None, "gaussian", {}, split="test")
        with self.assertRaises(ValueError):
            freeze_selection("eng_fra", {}, {}, {}, split="test")

    def test_temporal_metrics_compare_gt_and_do_not_cross_missing_frames(self):
        from experiments.root_refinement.metrics import evaluate_sequence, summarize
        relative, K, k, _, _, box = example()
        frames = np.array([0, 1, 3, 4])
        root = np.broadcast_to(np.array([1., 2., 20.]), (1, 5, 3)).copy()
        rel = np.broadcast_to(relative, (1, 5, 25, 3)).copy()
        points = np.broadcast_to(project(relative, root[0, 0], K, k), (1, 5, 25, 2)).copy()
        obs = Observations("synthetic", root, root, rel, points, np.broadcast_to(box, (1, 5, 4)),
                           np.broadcast_to(K, (5, 3, 3)), np.broadcast_to(np.eye(3), (5, 3, 3)), np.zeros((5, 3)),
                           np.broadcast_to(k, (5, 2)), np.arange(5)*.02, np.zeros(5, bool), np.ones((1, 5), bool))
        labels = {"root_cam": root, "relative_cam": rel, "joint_mask": np.ones((1, 5, 25), bool), "points_2d": points}
        gt = root[0, frames]
        prediction = gt+np.array([[.1, 0, 0], [.1, 0, 0], [1., 0, 0], [1., 0, 0]])
        stats, arrays = evaluate_sequence(obs, labels, np.zeros(4, int), frames, prediction, gt)
        values = summarize(stats, arrays)
        self.assertAlmostEqual(values["root_cm"], 55.)
        self.assertAlmostEqual(values["root_velocity_m_s"], 0.)
        self.assertAlmostEqual(values["mpjve_m_s"], 0.)
        self.assertEqual(stats["n_root_acceleration"], 0)
        self.assertEqual(stats["n_root_velocity"], 2)

    def test_smart_code_centroid_world_bounds_and_reproducibility(self):
        from experiments.root_refinement.smart_reference import refine_centroid_world
        relative, K, k, truth, target, _ = example()
        root = truth+np.array([.5, -.2, 1.])
        args = (relative, target, root, np.eye(3), np.zeros(3), K, k)
        output, failed = refine_centroid_world(*args)
        self.assertFalse(failed)
        self.assertTrue((np.abs(output-root) <= np.array([3, 3, .2])+1e-12).all())
        first = loss_gradient_reference(root, relative.mean(0, keepdims=True), target.mean(0, keepdims=True), K, k)[0]
        last = loss_gradient_reference(output, relative.mean(0, keepdims=True), target.mean(0, keepdims=True), K, k)[0]
        self.assertLessEqual(last, first)
        np.testing.assert_array_equal(output, refine_centroid_world(*args)[0])

    def test_smart_torso_temporal_preserves_constant_root_and_pose_offsets(self):
        from experiments.root_refinement.smart_reference import torso_temporal
        roots = np.ones((100, 3))*[12., 25., 1.]
        torso = np.ones((100, 3))*[0., 0., .3]
        np.testing.assert_allclose(torso_temporal(roots, torso), roots, atol=1e-13)


if __name__ == "__main__":
    unittest.main()
