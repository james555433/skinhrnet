import unittest

import numpy as np

from utils import diff_normalize_data, wavelength_target_hr


class DiffNormalizeDataTests(unittest.TestCase):
    def test_preserves_model_input_shape_and_returns_finite_values(self):
        frames = np.ones((4, 3, 2, 2), dtype=np.uint8)
        frames[1:] *= 2

        result = diff_normalize_data(frames)

        self.assertEqual(result.shape, frames.shape)
        self.assertEqual(result.dtype, np.float32)
        self.assertTrue(np.isfinite(result).all())
        self.assertTrue(np.all(result[-2:] == 0))

    def test_rejects_input_with_fewer_than_two_frames(self):
        with self.assertRaises(ValueError):
            diff_normalize_data(np.zeros((1, 3, 2, 2), dtype=np.float32))

    def test_parses_full_hr_value_from_target_filename(self):
        for heart_rate in (50, 99, 100):
            with self.subTest(heart_rate=heart_rate):
                filename = f"000099_state-40_hr-{heart_rate}.npy"
                self.assertEqual(wavelength_target_hr(filename), heart_rate)
        self.assertIsNone(wavelength_target_hr("not-a-target.npy"))


if __name__ == "__main__":
    unittest.main()
