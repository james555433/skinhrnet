import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.signal import welch

from aggregate import MobileNetv3PredictHR, PredictHR
from classification import TrueClassifier, clean_wavelength_signal
from utils import SAMPLE_FPS, diff_normalize_data, video_to_numpy


@dataclass(frozen=True)
class InferenceResult:
    classifier_true: bool
    heart_rate_bpm: float | None


def load_model(model_name, checkpoint_path, device):
    model_class = {
        "SkinHRNet": PredictHR,
        "SkinHRNet-lite": MobileNetv3PredictHR,
    }[model_name]
    model = model_class(pretrained=False).to(device)
    state = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def load_classifier(checkpoint_path, device):
    classifier = TrueClassifier().to(device)
    state = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )
    classifier.load_state_dict(state, strict=True)
    classifier.eval()
    return classifier


def estimate_heart_rate(wavelength):
    if wavelength.shape != (450,) or not np.isfinite(wavelength).all():
        raise ValueError("Predicted wavelength must be a finite 450-value vector.")
    if float(np.std(wavelength)) == 0:
        raise ValueError("Predicted wavelength is constant; HR cannot be estimated.")
    frequencies, power = welch(
        wavelength,
        fs=SAMPLE_FPS,
        nperseg=450,
        noverlap=360,
        window="hamming",
    )
    band = (frequencies > 0.75) & (frequencies < 4.0)
    if not np.any(band) or not np.isfinite(power[band]).any():
        raise ValueError("The wavelength trace does not support an HR estimate.")
    return float(frequencies[band][np.argmax(power[band])] * 60.0)


def classify_no_hr(wavelength, classifier, device):
    cleaned = clean_wavelength_signal(wavelength)
    signal_tensor = torch.from_numpy(cleaned).unsqueeze(0).to(device)
    with torch.inference_mode():
        logits = classifier(signal_tensor)
    if logits.shape != (1, 2) or not torch.isfinite(logits).all():
        raise ValueError("Classifier must return two finite class logits.")
    return int(logits.argmax(dim=1).item()) == 1


def infer(
    model_name,
    checkpoint_path,
    classifier_checkpoint_path,
    input_path,
    output_csv,
    device,
):
    checkpoint_path = Path(checkpoint_path)
    classifier_checkpoint_path = Path(classifier_checkpoint_path)
    input_path = Path(input_path)
    output_csv = Path(output_csv)
    if not checkpoint_path.is_file():
        raise FileNotFoundError("Wavelength checkpoint file was not found.")
    if not classifier_checkpoint_path.is_file():
        raise FileNotFoundError("Classifier checkpoint file was not found.")

    if input_path.suffix.lower() == ".npy":
        frames = np.load(input_path, allow_pickle=False)
        if frames.shape != (450, 3, 96, 96):
            raise ValueError("NumPy input must have shape (450, 3, 96, 96).")
        frames = diff_normalize_data(frames.astype(np.float32))
    else:
        frames = diff_normalize_data(video_to_numpy(input_path))

    model = load_model(model_name, checkpoint_path, device)
    classifier = load_classifier(classifier_checkpoint_path, device)
    input_tensor = torch.from_numpy(frames).unsqueeze(0).to(device)
    with torch.inference_mode():
        wavelength = model(input_tensor).detach().cpu().numpy().reshape(-1)
    wavelength = wavelength.astype(np.float32)
    classifier_true = classify_no_hr(wavelength, classifier, device)
    heart_rate = None if classifier_true else estimate_heart_rate(wavelength)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as destination:
        writer = csv.writer(destination)
        writer.writerow(["frame", "wavelength"])
        writer.writerows(enumerate(wavelength.tolist()))
    return InferenceResult(
        classifier_true=classifier_true,
        heart_rate_bpm=heart_rate,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Run classification-gated wavelength video inference."
    )
    parser.add_argument(
        "--model",
        choices=("SkinHRNet", "SkinHRNet-lite"),
        required=True,
    )
    parser.add_argument("--checkpoint", required=True, help="Wavelength model checkpoint.")
    parser.add_argument(
        "--classifier-checkpoint",
        required=True,
        help="Matching TrueClassifier checkpoint.",
    )
    parser.add_argument("--input", required=True, help="Video file or prepared .npy array.")
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    result = infer(
        args.model,
        args.checkpoint,
        args.classifier_checkpoint,
        args.input,
        args.output_csv,
        device,
    )
    if result.classifier_true:
        print("Classifier: True (no heart-rate estimate displayed).")
    else:
        print("Classifier: False.")
        print(f"Estimated heart rate: {result.heart_rate_bpm:.1f} bpm")


if __name__ == "__main__":
    main()
