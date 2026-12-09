from __future__ import annotations

import unittest

import numpy as np

from field_converter.postprocessing import SmoothingConfig, smooth_root_world


class ButterworthSmoothingTests(unittest.TestCase):
    def test_physical_attenuation_without_phase_shift_on_all_world_axes(self) -> None:
        fps = 50.0
        times = np.arange(1500) / fps
        frequencies = np.array([1.0, 2.5, 5.0])
        # Separate frequencies and offsets expose accidental filtering of XYZ
        # as samples or loss of absolute field coordinates.
        roots = np.array([20., -10., 1.]) + np.sin(2 * np.pi * times[:, None] * frequencies)
        result = smooth_root_world(roots, times, SmoothingConfig(family="butterworth"))
        interior = slice(250, -250)
        for axis, frequency in enumerate(frequencies):
            t = times[interior]
            design = np.c_[np.ones(len(t)), np.sin(2 * np.pi * frequency * t),
                           np.cos(2 * np.pi * frequency * t)]
            offset, in_phase, quadrature = np.linalg.lstsq(design, result[interior, axis], rcond=None)[0]
            # Analog Butterworth response under the bilinear transform, squared
            # because the signal is filtered forward and backward.
            ratio = np.tan(np.pi * frequency / fps) / np.tan(np.pi * 2.0 / fps)
            expected_gain = 1 / (1 + ratio**6)
            self.assertAlmostEqual(offset, roots[0, axis], places=7)
            self.assertAlmostEqual(in_phase, expected_gain, places=7)
            self.assertLess(abs(quadrature), 1e-7)
        self.assertLess(np.std(result[interior, 2]), 0.01 * np.std(roots[interior, 2]))

    def test_cutoff_uses_actual_sampling_rate(self) -> None:
        gains = []
        for fps in (25., 100.):
            times = np.arange(int(30 * fps)) / fps
            wave = np.sin(2 * np.pi * 2.5 * times)
            roots = np.broadcast_to(wave[:, None], (len(times), 3)).copy()
            result = smooth_root_world(roots, times, SmoothingConfig(family="butterworth"))
            middle = (times >= 5) & (times < 25)
            measured = np.dot(result[middle, 0], wave[middle]) / np.dot(wave[middle], wave[middle])
            ratio = np.tan(np.pi * 2.5 / fps) / np.tan(np.pi * 2.0 / fps)
            self.assertAlmostEqual(measured, 1 / (1 + ratio**6), places=7)
            gains.append(measured)
        # A hardcoded 50 FPS would yield very different physical attenuation.
        self.assertLess(abs(gains[0] - gains[1]), .03)

    def test_every_missing_index_is_a_barrier_even_with_large_max_gap(self) -> None:
        rng = np.random.default_rng(19)
        times = np.arange(243) / 50
        roots = rng.normal(0, .1, (243, 3))
        roots[81:] += 100
        roots[162:] += 100
        roots[80] = np.nan
        roots[161] = 9999  # finite, but not an observed frame
        mask = np.ones(len(times), bool)
        mask[161] = False
        cfg = SmoothingConfig(family="butterworth", max_gap_s=100)
        result = smooth_root_world(roots, times, cfg, valid_mask=mask)
        for start, stop in ((0, 80), (81, 161), (162, 243)):
            expected = smooth_root_world(roots[start:stop], times[start:stop], cfg)
            np.testing.assert_allclose(result[start:stop], expected, atol=1e-12)
        self.assertTrue(np.isnan(result[80]).all())
        np.testing.assert_array_equal(result[161], roots[161])
        resets = np.zeros(len(times), bool)
        resets[[80, 161]] = True  # reset before an absent observation
        np.testing.assert_array_equal(smooth_root_world(roots, times, cfg, valid_mask=mask,
                                                       reset_mask=resets), result)

    def test_resets_and_long_time_gaps_are_barriers(self) -> None:
        rng = np.random.default_rng(23)
        roots = rng.normal(0, .1, (240, 3))
        roots[80:] += 100
        roots[160:] += 100
        times = np.arange(240) / 50
        times[160:] += 2
        resets = np.zeros(240, bool)
        resets[80] = True
        cfg = SmoothingConfig(family="butterworth")
        result = smooth_root_world(roots, times, cfg, reset_mask=resets)
        for start, stop in ((0, 80), (80, 160), (160, 240)):
            expected = smooth_root_world(roots[start:stop], times[start:stop], cfg)
            np.testing.assert_allclose(result[start:stop], expected, atol=1e-12)
        # Raising max_gap_s cannot turn a temporal jump into an implicit
        # regularly sampled digital-filter observation.
        with self.assertRaisesRegex(ValueError, "regularly spaced timestamps"):
            smooth_root_world(roots, times, SmoothingConfig(family="butterworth", max_gap_s=100),
                              reset_mask=resets)

    def test_preserves_inputs_masks_nonfinite_rows_and_empty_trajectories(self) -> None:
        rng = np.random.default_rng(29)
        roots = rng.normal(size=(180, 3)).astype(np.float32)
        roots[70] = [np.nan, 12, 13]
        roots[71] = [np.inf, 22, 23]
        mask = np.ones(180, bool)
        mask[130] = False
        resets = np.zeros(180, bool)
        resets[40] = True
        times = np.arange(180) / 50
        originals = [value.copy() for value in (roots, times, mask, resets)]
        result = smooth_root_world(roots, times, SmoothingConfig(family="butterworth"),
                                   valid_mask=mask, reset_mask=resets)
        self.assertFalse(np.shares_memory(result, roots))
        for original, value in zip(originals, (roots, times, mask, resets)):
            np.testing.assert_array_equal(value, original)
        np.testing.assert_array_equal(result[[70, 71, 130]], roots[[70, 71, 130]])
        empty = smooth_root_world(np.empty((0, 3)), np.empty(0), SmoothingConfig(family="butterworth"))
        self.assertEqual(empty.shape, (0, 3))
        np.testing.assert_array_equal(smooth_root_world(roots, times, SmoothingConfig(family="butterworth"),
                                                       valid_mask=np.zeros(180, bool)), roots)

    def test_config_roundtrip_records_offline_whole_segment_context(self) -> None:
        config = SmoothingConfig(family="butterworth", cutoff_hz=3.0, order=5, min_segment_frames=40)
        payload = config.to_dict()
        self.assertFalse(payload["causal"])
        self.assertEqual(payload["context"], "whole_segment")
        self.assertEqual(SmoothingConfig.from_dict(payload), config)
        self.assertEqual(SmoothingConfig.from_dict({"family": "butterworth"}).cutoff_hz, 2.0)
        with self.assertRaisesRegex(ValueError, "Unknown smoothing fields"):
            SmoothingConfig.from_dict({"family": "butterworth", "cutoff": 2})

    def test_invalid_cutoff_order_and_minimum_length_fail_clearly(self) -> None:
        for value in (0, -1, np.inf, np.nan, True, "2"):
            with self.subTest(cutoff=value), self.assertRaisesRegex(ValueError, "cutoff_hz"):
                SmoothingConfig(family="butterworth", cutoff_hz=value)
        for name in ("order", "min_segment_frames"):
            for value in (0, -1, 2.5, np.inf, np.nan, True, "3"):
                with self.subTest(name=name, value=value), self.assertRaisesRegex(ValueError, name):
                    SmoothingConfig(family="butterworth", **{name: value})
        roots = np.zeros((80, 3))
        times = np.arange(80) / 10
        for cutoff in (5., 6.):
            with self.subTest(cutoff=cutoff), self.assertRaisesRegex(ValueError, "Nyquist"):
                smooth_root_world(roots, times, SmoothingConfig(family="butterworth", cutoff_hz=cutoff))

    def test_irregular_sampling_is_rejected_without_implicit_interpolation(self) -> None:
        roots = np.zeros((80, 3))
        times = np.arange(80) / 50
        times[40:] += .005
        with self.assertRaisesRegex(ValueError, "regularly spaced timestamps"):
            smooth_root_world(roots, times, SmoothingConfig(family="butterworth"))
        # Gaussian still uses actual timestamps and supports the same irregular input.
        np.testing.assert_array_equal(smooth_root_world(roots, times, SmoothingConfig(family="gaussian")), roots)
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            smooth_root_world(roots, np.zeros(80), SmoothingConfig(family="butterworth"))

    def test_short_segments_and_high_order_padding_keep_measurements(self) -> None:
        rng = np.random.default_rng(31)
        for length in (0, 1, 2, 31):
            roots = rng.normal(size=(length, 3))
            result = smooth_root_world(roots, np.arange(length) / 50, SmoothingConfig(family="butterworth"))
            np.testing.assert_array_equal(result, roots)
        roots = rng.normal(size=(35, 3))
        # The default padding for order 12 is 39, which exceeds this segment
        # even with an explicitly relaxed minimum segment length.
        result = smooth_root_world(roots, np.arange(35) / 50,
                                   SmoothingConfig(family="butterworth", order=12, min_segment_frames=1))
        np.testing.assert_array_equal(result, roots)
        filtered = smooth_root_world(roots, np.arange(35) / 50, SmoothingConfig(family="butterworth"))
        self.assertGreater(np.linalg.norm(filtered - roots), 1)


if __name__ == "__main__":
    unittest.main()
