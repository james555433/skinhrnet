import numpy as np
import torch.nn as nn
import neurokit2 as nk


class TrueClassifier(nn.Module):
    def __init__(self, input_size=450):
        super().__init__()
        self.fc1 = nn.Linear(input_size, 2)

    def forward(self, x):
        return self.fc1(x)


def clean_wavelength_signal(wavelength):
    wavelength = np.asarray(wavelength, dtype=np.float32)
    if wavelength.shape != (450,) or not np.isfinite(wavelength).all():
        raise ValueError("Wavelength signal must be a finite 450-value vector.")

    signals, _ = nk.ppg_process(wavelength, sampling_rate=30)
    cleaned = np.asarray(signals["PPG_Clean"], dtype=np.float32)
    if cleaned.shape != (450,) or not np.isfinite(cleaned).all():
        raise ValueError("Wavelength cleaning did not produce a finite 450-value signal.")
    return cleaned
