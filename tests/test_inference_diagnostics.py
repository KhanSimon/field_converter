from __future__ import annotations

import unittest

import numpy as np

from field_converter.inference.diagnostics import smoothing_diagnostics
from field_converter.postprocessing import SmoothingConfig, smooth_root_world


class InferenceDiagnosticsTests(unittest.TestCase):
    def test_known_signal_quantifies_amplitude_reduction_in_centimetres(self) -> None:
        fps, frequency, length = 50., 5., 1500
        times = np.arange(length) / fps
        amplitudes = np.array([[.1, .2, .05], [.2, .4, .1]])
        phases = np.array([0., np.pi / 3])
        sine = np.sin(2 * np.pi * frequency * times[None] + phases[:, None])
        raw = sine[..., None] * amplitudes[:, None]
        final = .25 * raw
        result = smoothing_diagnostics(raw, final, times, valid_mask=np.ones(raw.shape[:2], bool))

        self.assertEqual(result["num_observed_positions"], 2 * length)
        self.assertEqual(result["before"]["num_triples"], 2 * (length - 2))
        self.assertEqual(result["before"]["num_highpass_positions"], 2 * (length - 100))
        # D² sin(omega*t) = -4 sin²(omega/2) sin(omega*t), per frame.
        second_norms = (4 * np.sin(np.pi * frequency / fps)**2 *
                        np.abs(sine[:, 1:-1]) * np.linalg.norm(amplitudes, axis=-1)[:, None])
        self.assertAlmostEqual(result["before"]["median_second_difference_cm"],
                               float(np.median(second_norms) * 100), places=10)
        self.assertAlmostEqual(result["before"]["p95_second_difference_cm"],
                               float(np.percentile(second_norms, 95) * 100), places=10)
        # The high-pass is applied twice; use its analytic bilinear-transform
        # response rather than reproducing the diagnostic's SciPy operations.
        ratio = np.tan(np.pi * 3 / fps) / np.tan(np.pi * frequency / fps)
        highpass_gain = 1 / (1 + ratio**6)
        expected_rms_cm = 100 * highpass_gain * np.sqrt(np.mean(np.sum(amplitudes**2, axis=-1)) / 2)
        self.assertAlmostEqual(result["before"]["hp3hz_pooled_rms_cm"], expected_rms_cm, places=5)
        for reduction in result["reduction_percent"].values():
            self.assertAlmostEqual(reduction, 75., places=10)
        expected_shift_cm = 75 * np.sqrt(np.mean(np.sum(raw**2, axis=-1)))
        self.assertAlmostEqual(result["root_shift_rms_cm"], expected_shift_cm, places=10)

    def test_butterworth_reduces_fast_jitter_while_retaining_motion(self) -> None:
        times = np.arange(1000) / 50
        raw = np.c_[.5 * times + .12 * np.sin(2 * np.pi * 5 * times),
                    np.full(len(times), 10.), np.full(len(times), 1.)]
        final = smooth_root_world(raw, times, SmoothingConfig(family="butterworth"))
        result = smoothing_diagnostics(raw[None], final[None], times,
                                       valid_mask=np.ones((1, len(times)), bool))
        self.assertGreater(result["reduction_percent"]["median_second_difference_cm"], 95)
        self.assertGreater(result["reduction_percent"]["hp3hz_pooled_rms_cm"], 95)
        # The displacement measures removal of the 12 cm sinusoid, whose RMS
        # is around 8.5 cm, not a position error relative to ground truth.
        self.assertGreater(result["root_shift_rms_cm"], 7)
        self.assertLess(result["root_shift_rms_cm"], 10)

    def test_identity_has_zero_reduction_and_zero_root_shift(self) -> None:
        times = np.arange(300) / 50
        raw = np.broadcast_to(np.sin(2 * np.pi * 5 * times)[None, :, None], (1, 300, 3)).copy()
        result = smoothing_diagnostics(raw, raw, times, valid_mask=np.ones((1, 300), bool))
        self.assertEqual(result["before"], result["after"])
        self.assertEqual(set(result["reduction_percent"].values()), {0.})
        self.assertEqual(result["root_shift_rms_cm"], 0.)
        self.assertEqual(result["root_shift_p95_cm"], 0.)

    def test_masks_missing_rows_and_resets_exclude_large_discontinuous_jumps(self) -> None:
        times = np.arange(900) / 50
        raw = np.zeros((1, 900, 3))
        raw[:, 300:600] = 1000.
        raw[:, 600:] = -3000.
        raw[:, 100] = 9999.
        raw[:, 300] = np.nan
        mask = np.ones((1, 900), bool)
        mask[:, 100] = False
        resets = np.zeros((1, 900), bool)
        resets[:, 600] = True
        result = smoothing_diagnostics(raw, raw.copy(), times, valid_mask=mask, reset_masks=resets)
        # Segments: 100, 199, 299 and 300 frames. Missing rows never get
        # manufactured, and only the last two segments support HP3.
        self.assertEqual(result["num_observed_positions"], 898)
        self.assertEqual(result["before"]["num_triples"], 98 + 197 + 297 + 298)
        self.assertEqual(result["before"]["num_highpass_positions"], 199 + 200)
        self.assertEqual(result["before"]["p95_second_difference_cm"], 0.)
        self.assertLess(result["before"]["hp3hz_pooled_rms_cm"], 1e-8)

    def test_temporal_gaps_and_different_identities_never_contribute_jumps(self) -> None:
        times = np.arange(600) / 50
        times[300:] += 1
        raw = np.zeros((2, 600, 3))
        raw[:, 300:] = 1000.
        raw[1] += 3000.
        result = smoothing_diagnostics(raw, raw.copy(), times, valid_mask=np.ones((2, 600), bool))
        self.assertEqual(result["before"]["num_triples"], 4 * 298)
        self.assertEqual(result["before"]["num_highpass_positions"], 4 * 200)
        self.assertEqual(result["before"]["median_second_difference_cm"], 0.)
        self.assertLess(result["before"]["hp3hz_pooled_rms_cm"], 1e-8)

    def test_short_or_unobserved_segments_have_no_highpass_metric(self) -> None:
        times = np.arange(255) / 50
        raw = np.broadcast_to(np.sin(times)[None, :, None], (1, 255, 3)).copy()
        result = smoothing_diagnostics(raw, raw.copy(), times, valid_mask=np.ones((1, 255), bool))
        for measured in (result["before"], result["after"]):
            self.assertIsNone(measured["hp3hz_pooled_rms_cm"])
            self.assertEqual(measured["num_highpass_positions"], 0)
            self.assertEqual(measured["num_triples"], 253)
        self.assertIsNone(result["reduction_percent"]["hp3hz_pooled_rms_cm"])
        unobserved = smoothing_diagnostics(raw, raw.copy(), times, valid_mask=np.zeros((1, 255), bool))
        self.assertEqual(unobserved["num_observed_positions"], 0)
        self.assertEqual(unobserved["before"]["num_triples"], 0)
        self.assertIsNone(unobserved["before"]["median_second_difference_cm"])
        self.assertIsNone(unobserved["root_shift_rms_cm"])

    def test_irregular_sampling_or_low_nyquist_skips_highpass_without_resampling(self) -> None:
        raw = np.broadcast_to(np.sin(np.arange(500) * .7)[None, :, None], (1, 500, 3)).copy()
        irregular = np.arange(500) / 50
        irregular[250:] += .003  # no missing index and shorter than the gap threshold
        for times in (irregular, np.arange(500) / 5):
            with self.subTest(times=times[:2]):
                result = smoothing_diagnostics(raw, raw.copy(), times, valid_mask=np.ones((1, 500), bool))
                self.assertEqual(result["num_observed_positions"], 500)
                self.assertEqual(result["before"]["num_triples"], 498)
                self.assertEqual(result["before"]["num_highpass_positions"], 0)
                self.assertIsNone(result["before"]["hp3hz_pooled_rms_cm"])
                self.assertEqual(result["reduction_percent"]["median_second_difference_cm"], 0.)

    def test_inputs_remain_unchanged_and_only_common_finite_rows_are_compared(self) -> None:
        rng = np.random.default_rng(17)
        raw = rng.normal(size=(2, 350, 3)).astype(np.float32)
        final = (.8 * raw).astype(np.float32)
        raw[0, 100, 0] = np.nan
        final[1, 120, 2] = np.nan
        mask = np.ones((2, 350), bool)
        mask[0, 200] = False
        resets = np.zeros_like(mask)
        resets[1, 250] = True
        times = np.arange(350) / 50
        inputs = (raw, final, times, mask, resets)
        originals = [value.copy() for value in inputs]
        result = smoothing_diagnostics(raw, final, times, valid_mask=mask, reset_masks=resets)
        self.assertEqual(result["num_observed_positions"], 697)
        for value, original in zip(inputs, originals):
            np.testing.assert_array_equal(value, original)


if __name__ == "__main__":
    unittest.main()
