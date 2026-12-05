import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from generate_clean_targets import generate_clean_signal, generate_clean_targets


class FakeNeuroKit(types.ModuleType):
    def __init__(self):
        super().__init__("neurokit2")
        self.simulation_arguments = []
        self.process_arguments = []

    def ppg_simulate(self, **kwargs):
        self.simulation_arguments.append(kwargs)
        return np.arange(900, dtype=np.float64)

    def ppg_process(self, signal, sampling_rate):
        self.process_arguments.append((np.asarray(signal).copy(), sampling_rate))
        return {"PPG_Clean": np.asarray(signal, dtype=np.float32)}, {}


class GenerateCleanTargetsTests(unittest.TestCase):
    def test_simulates_at_60hz_downsamples_then_cleans_at_30hz(self):
        neurokit = FakeNeuroKit()
        with patch.dict(sys.modules, {"neurokit2": neurokit}):
            result = generate_clean_signal(72, 38)

        self.assertEqual(result.shape, (450,))
        self.assertEqual(result.dtype, np.float32)
        self.assertEqual(
            neurokit.simulation_arguments,
            [
                {
                    "duration": 15,
                    "sampling_rate": 60,
                    "heart_rate": 72,
                    "random_state": 38,
                }
            ],
        )
        sampled_signal, sampling_rate = neurokit.process_arguments[0]
        np.testing.assert_array_equal(sampled_signal, np.arange(900)[::2])
        self.assertEqual(sampling_rate, 30)

    def test_writes_random_training_states_and_fixed_validation_targets(self):
        neurokit = FakeNeuroKit()
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            train_dir = root / "peridogram_dataset" / "train"
            validation_dir = root / "mock_wavelength_norm"
            with patch.dict(sys.modules, {"neurokit2": neurokit}):
                counts = generate_clean_targets(
                    train_dir,
                    validation_dir,
                    heart_rate_range=(72, 72),
                    train_state_range=(1, 2),
                    validation_state=0,
                )

            self.assertEqual(counts, (2, 1))
            self.assertEqual(
                sorted(path.name for path in train_dir.glob("*.npy")),
                [
                    "000000_state-1_hr-72.npy",
                    "000001_state-2_hr-72.npy",
                ],
            )
            self.assertTrue(
                (validation_dir / "mock_wavelength_72.npy").is_file()
            )
            self.assertEqual(
                np.load(validation_dir / "mock_wavelength_72.npy").shape,
                (450,),
            )


if __name__ == "__main__":
    unittest.main()
