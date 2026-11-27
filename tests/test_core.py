import unittest
import tempfile
from pathlib import Path

import numpy as np

from tvl2020 import TVLResult, compute_loudness, phon_to_sone, sone_to_phon
from tvl2020.core import _resample_to_32k


class TestTVLPort(unittest.TestCase):
    def test_resampler_output_length(self):
        x = np.random.default_rng(0).normal(size=(1000, 2))
        y = _resample_to_32k(x, 44100, chunk_size=127)
        self.assertEqual(y.shape, (1000 * 32000 // 44100, 2))
        self.assertTrue(np.isfinite(y).all())

    def test_mono_is_duplicated(self):
        fs = 32000
        t = np.arange(fs // 20) / fs
        x = 0.05 * np.sin(2 * np.pi * 1000 * t)
        result = compute_loudness(
            x, fs, 100, batch_size=128, use_numba=False
        )
        np.testing.assert_allclose(
            result.instantaneous_specific_loudness_left,
            result.instantaneous_specific_loudness_right,
            rtol=0,
            atol=0,
        )
        self.assertEqual(result.short_term_loudness.size, 51)

    def test_stereo_channels_are_preserved(self):
        fs = 32000
        t = np.arange(fs // 20) / fs
        x = np.column_stack(
            [0.05 * np.sin(2 * np.pi * 500 * t), 0.05 * np.sin(2 * np.pi * 2000 * t)]
        )
        result = compute_loudness(x, fs, 100, batch_size=128, use_numba=False)
        self.assertFalse(
            np.allclose(
                result.instantaneous_specific_loudness_left,
                result.instantaneous_specific_loudness_right,
            )
        )

    def test_sone_phon_round_trip(self):
        values = np.asarray([0.1, 1.0, 10.0, 100.0])
        np.testing.assert_allclose(phon_to_sone(sone_to_phon(values)), values, rtol=1e-5)

    def test_mat4_compatible_npz_export(self):
        # Six frames are grouped into two rows of three samples to keep this
        # test small; production defaults remain 400 x 1000.
        n_frames = 6
        specific = np.tile(np.arange(150, dtype=np.float64), (n_frames, 1))
        per_frame = specific.sum(axis=1) / 4.0
        values = np.arange(n_frames, dtype=np.float64)
        result = TVLResult(
            loudness_sone=1.0,
            short_term_loudness=values + 10,
            long_term_loudness=values + 20,
            instantaneous_loudness_left=per_frame,
            instantaneous_loudness_right=per_frame + 1,
            short_term_loudness_left=values + 30,
            short_term_loudness_right=values + 31,
            long_term_loudness_left=values + 40,
            long_term_loudness_right=values + 41,
            instantaneous_specific_loudness_left=specific,
            instantaneous_specific_loudness_right=specific + 1,
            short_term_specific_loudness_left=specific + 2,
            short_term_specific_loudness_right=specific + 3,
        )

        with tempfile.TemporaryDirectory() as tmp:
            prefix = Path(tmp) / "my_transform"
            saved_path = result.save(prefix, stimulus_length=0.006)
            self.assertEqual(saved_path, prefix.with_suffix(".npz"))

            with np.load(str(prefix.with_suffix(".npz"))) as trans_dict:
                self.assertEqual(
                    set(trans_dict.files),
                    {"IL", "IL1", "IL2", "IL3", "IL4", "IL5", "IL6", "IL7", "IL8", "IL9", "STL"},
                )
                for key in trans_dict.files:
                    self.assertEqual(trans_dict[key].shape, (6,))

                np.testing.assert_array_equal(
                    trans_dict["IL"], per_frame
                )
                np.testing.assert_array_equal(
                    trans_dict["STL"], (values + 30)
                )
                # MATLAB 1:16 and 16:32 share one boundary bin.
                self.assertEqual(trans_dict["IL1"][0], np.sum(np.arange(0, 16)))
                self.assertEqual(trans_dict["IL2"][0], np.sum(np.arange(15, 32)))
                self.assertEqual(trans_dict["IL9"][0], np.sum(np.arange(127, 150)))

    def test_mat4_compatible_npz_export_rejects_short_result(self):
        n_frames = 2
        specific = np.zeros((n_frames, 150), dtype=np.float64)
        values = np.zeros(n_frames, dtype=np.float64)
        result = TVLResult(
            loudness_sone=0.0,
            short_term_loudness=values,
            long_term_loudness=values,
            instantaneous_loudness_left=values,
            instantaneous_loudness_right=values,
            short_term_loudness_left=values,
            short_term_loudness_right=values,
            long_term_loudness_left=values,
            long_term_loudness_right=values,
            instantaneous_specific_loudness_left=specific,
            instantaneous_specific_loudness_right=specific,
            short_term_specific_loudness_left=specific,
            short_term_specific_loudness_right=specific,
        )
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "only 2 frames"):
                result.save(Path(tmp) / "too_short", stimulus_length=0.003)

    def test_export_uses_requested_stimulus_length_and_flattened_values(self):
        n_frames = 12
        specific = np.tile(np.arange(150, dtype=np.float64), (n_frames, 1))
        values = np.arange(n_frames, dtype=np.float64)
        result = TVLResult(
            loudness_sone=1.0,
            short_term_loudness=values,
            long_term_loudness=values,
            instantaneous_loudness_left=values + 1,
            instantaneous_loudness_right=values + 2,
            short_term_loudness_left=values + 3,
            short_term_loudness_right=values + 4,
            long_term_loudness_left=values + 5,
            long_term_loudness_right=values + 6,
            instantaneous_specific_loudness_left=specific,
            instantaneous_specific_loudness_right=specific,
            short_term_specific_loudness_left=specific,
            short_term_specific_loudness_right=specific,
        )
        with tempfile.TemporaryDirectory() as tmp:
            prefix = Path(tmp) / "stimulus"
            result.save(prefix, stimulus_length=0.008)
            with np.load(prefix.with_suffix(".npz")) as transforms:
                for key in transforms.files:
                    self.assertEqual(transforms[key].shape, (8,))
                np.testing.assert_array_equal(transforms["IL"], values[:8] + 1)
                np.testing.assert_array_equal(transforms["STL"], values[:8] + 3)

    def test_export_requires_millisecond_precision(self):
        n_frames = 3
        specific = np.zeros((n_frames, 150), dtype=np.float64)
        values = np.zeros(n_frames, dtype=np.float64)
        result = TVLResult(
            loudness_sone=0.0,
            short_term_loudness=values,
            long_term_loudness=values,
            instantaneous_loudness_left=values,
            instantaneous_loudness_right=values,
            short_term_loudness_left=values,
            short_term_loudness_right=values,
            long_term_loudness_left=values,
            long_term_loudness_right=values,
            instantaneous_specific_loudness_left=specific,
            instantaneous_specific_loudness_right=specific,
            short_term_specific_loudness_left=specific,
            short_term_specific_loudness_right=specific,
        )
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "millisecond precision"):
                result.save(Path(tmp) / "bad_duration", stimulus_length=0.0015)


if __name__ == "__main__":
    unittest.main()
