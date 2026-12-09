from __future__ import annotations

import unittest

import numpy as np

from field_converter.inference.resampling import (
    build_resampling_plan,
    resample_continuous,
    resample_rotations,
)


def _rotation_z(degrees: float) -> np.ndarray:
    radians = np.deg2rad(degrees)
    cosine = np.cos(radians)
    sine = np.sin(radians)
    return np.array(
        [[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


class ResamplingTests(unittest.TestCase):
    def test_upsampling_25_to_50_preserves_source_samples(self) -> None:
        plan = build_resampling_plan(5, source_fps=25.0, target_fps=50.0)
        source = (2.0 * np.arange(5, dtype=np.float32))[:, None]

        result = resample_continuous(source, plan)

        self.assertEqual(plan.mode, "interpolate")
        self.assertEqual(plan.target_num_frames, 9)
        np.testing.assert_allclose(plan.source_positions, np.arange(9) * 0.5)
        np.testing.assert_allclose(result[:, 0], np.arange(9, dtype=np.float32))
        np.testing.assert_array_equal(result[::2], source)

    def test_upsampling_does_not_bridge_missing_source_endpoint(self) -> None:
        plan = build_resampling_plan(3, source_fps=25.0, target_fps=50.0)
        source = np.array([0.0, np.nan, 2.0], dtype=np.float32)

        result = resample_continuous(source, plan)

        self.assertEqual(result[0], 0.0)
        self.assertEqual(result[-1], 2.0)
        self.assertTrue(np.isnan(result[1:4]).all())

    def test_downsampling_selects_nearest_source_samples(self) -> None:
        plan = build_resampling_plan(6, source_fps=100.0, target_fps=50.0)
        source = np.arange(6, dtype=np.float32)

        result = resample_continuous(source, plan)

        self.assertEqual(plan.mode, "sample")
        np.testing.assert_array_equal(plan.nearest_source_indices, [0, 2, 4])
        np.testing.assert_array_equal(result, [0.0, 2.0, 4.0])

    def test_equal_fps_is_an_exact_noop(self) -> None:
        plan = build_resampling_plan(4, source_fps=50.0, target_fps=50.0)
        source = np.array([[1.0], [np.nan], [3.0], [4.0]], dtype=np.float32)

        result = resample_continuous(source, plan)

        self.assertEqual(plan.mode, "identity")
        np.testing.assert_array_equal(result, source)
        self.assertIsNot(result, source)

    def test_rotation_upsampling_uses_valid_halfway_rotation(self) -> None:
        plan = build_resampling_plan(2, source_fps=25.0, target_fps=50.0)
        source = np.stack([_rotation_z(0.0), _rotation_z(90.0)], axis=0)

        result = resample_rotations(source, plan)

        np.testing.assert_allclose(result[0], source[0], atol=1e-12)
        np.testing.assert_allclose(result[1], _rotation_z(45.0), atol=1e-12)
        np.testing.assert_allclose(result[2], source[1], atol=1e-12)
        np.testing.assert_allclose(result[1].T @ result[1], np.eye(3), atol=1e-12)
        np.testing.assert_allclose(np.linalg.det(result[1]), 1.0, atol=1e-12)

    def test_invalid_fps_is_rejected(self) -> None:
        for fps in (0.0, -1.0, np.nan, np.inf):
            with self.subTest(fps=fps), self.assertRaises(ValueError):
                build_resampling_plan(2, source_fps=fps, target_fps=50.0)


if __name__ == "__main__":
    unittest.main()
