import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from utils import diff_normalize_data, wavelength_target_hr


rng = np.random.default_rng(12345)


class VideoDataset(Dataset):
    def __init__(
        self,
        csv_file,
        random_wl_path=None,
        transform=None,
        diff_input=False,
        zero_sine=False,
        mock_wavelength_path="mock_wavelength_norm",
    ):
        self.video_np_list = pd.read_csv(csv_file)
        required = {"path", "hr"}
        missing = required - set(self.video_np_list.columns)
        if missing:
            raise ValueError(f"CSV is missing required columns: {sorted(missing)}")
        self.filepath = Path(random_wl_path) if random_wl_path else None
        self.wl_dict = os.listdir(self.filepath) if self.filepath else []
        self.transform = transform
        self.diff_input = diff_input
        self.mock_wavelength_path = Path(mock_wavelength_path)
        self.zeroes = np.zeros(450, dtype=np.float32)
        if zero_sine:
            self.zeroes = np.load(
                Path("mock_wavelength") / "mock_wavelength_0_sinewave.npy",
                allow_pickle=False,
            ).astype(np.float32)

    def __len__(self):
        return len(self.video_np_list)

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = int(idx.item())
        row = self.video_np_list.iloc[idx]
        hr = int(row["hr"])
        frames = np.load(row["path"], allow_pickle=False)
        frames = np.asarray(frames, dtype=np.float32)
        if frames.shape != (450, 3, 96, 96):
            raise ValueError("Video arrays must have shape (450, 3, 96, 96).")
        checkout = frames
        if self.diff_input:
            frames = diff_normalize_data(frames)

        if hr == 0:
            wavelength = self.zeroes
        elif self.filepath is not None:
            candidates = [
                name
                for name in self.wl_dict
                if wavelength_target_hr(name) == hr
            ]
            if not candidates:
                raise FileNotFoundError(
                    f"No wavelength target is available for HR value {hr}."
                )
            target_name = rng.choice(candidates)
            wavelength = np.load(
                self.filepath / target_name, allow_pickle=False
            ).astype(np.float32)
        else:
            wavelength = np.load(
                self.mock_wavelength_path / f"mock_wavelength_{hr}.npy",
                allow_pickle=False,
            ).astype(np.float32)

        if wavelength.shape != (450,):
            raise ValueError("Wavelength targets must have shape (450,).")
        sample = {
            "video": frames,
            "wavelength": wavelength,
            "checkout": checkout,
        }
        return self.transform(sample) if self.transform else sample
