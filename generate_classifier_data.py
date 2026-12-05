import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from aggregate import MobileNetv3PredictHR, PredictHR
from classification import clean_wavelength_signal
from utils import diff_normalize_data


FOLD_COUNT = 4
FRAME_SHAPE = (450, 3, 96, 96)


def load_wavelength_model(model_name, checkpoint_path, device):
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


def predict_wavelength(model, array_path, device):
    frames = np.load(array_path, allow_pickle=False)
    if frames.shape != FRAME_SHAPE:
        raise ValueError(f"NumPy input must have shape {FRAME_SHAPE}.")
    frames = diff_normalize_data(frames.astype(np.float32))
    input_tensor = torch.from_numpy(frames).unsqueeze(0).to(device)
    with torch.inference_mode():
        wavelength = model(input_tensor).detach().cpu().numpy().reshape(-1)
    wavelength = np.asarray(wavelength, dtype=np.float32)
    if wavelength.shape != (450,) or not np.isfinite(wavelength).all():
        raise ValueError("Wavelength model must return 450 finite values.")
    return wavelength


def generate_classifier_data(
    index_csv,
    checkpoint_template,
    output_dir,
    output_csv,
    model_name="SkinHRNet",
    device=None,
):
    index_csv = Path(index_csv)
    output_dir = Path(output_dir)
    output_csv = Path(output_csv)
    checkpoint_template = str(checkpoint_template)
    device = device or torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    with index_csv.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        required = {"path", "hr", "fold"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Input CSV is missing columns: {sorted(missing)}")
        rows = list(reader)
    if not rows:
        raise ValueError("Input index CSV contains no recordings.")

    normalized_rows = []
    for row_number, row in enumerate(rows, start=2):
        try:
            hr = int(row["hr"])
            fold = int(row["fold"])
        except ValueError as exc:
            raise ValueError(f"Invalid HR or fold on input row {row_number}.") from exc
        if fold not in {-1, 0, 1, 2, 3}:
            raise ValueError(f"Unsupported fold on input row {row_number}.")
        array_path = Path(row["path"]).expanduser()
        if not array_path.is_absolute():
            array_path = index_csv.parent / array_path
        if not array_path.is_file():
            raise FileNotFoundError(f"NumPy array missing on input row {row_number}.")
        normalized_rows.append(
            {
                "path": array_path.resolve(),
                "hr": hr,
                "fold": fold,
            }
        )

    checkpoint_paths = {
        fold: Path(checkpoint_template.format(fold=fold))
        for fold in range(1, FOLD_COUNT + 1)
    }
    for checkpoint_path in checkpoint_paths.values():
        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Wavelength checkpoint missing: {checkpoint_path}"
            )
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError("Output directory must be empty.")
    if output_csv.exists():
        raise FileExistsError("Output index CSV already exists.")

    predicted = {}
    holdout_sums = {
        index: np.zeros(450, dtype=np.float32)
        for index, row in enumerate(normalized_rows)
        if row["fold"] == -1
    }
    for fold in range(FOLD_COUNT):
        model = load_wavelength_model(
            model_name,
            checkpoint_paths[fold + 1],
            device,
        )
        for index, row in enumerate(normalized_rows):
            if row["fold"] == fold:
                predicted[index] = predict_wavelength(
                    model,
                    row["path"],
                    device,
                )
            elif row["fold"] == -1:
                holdout_sums[index] += predict_wavelength(
                    model,
                    row["path"],
                    device,
                ) / FOLD_COUNT
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    predicted.update(holdout_sums)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    output_rows = []
    for index, row in enumerate(normalized_rows):
        clean_signal = clean_wavelength_signal(predicted[index])
        signal_path = output_dir / f"signal_{index:06d}.npy"
        np.save(signal_path, clean_signal, allow_pickle=False)
        output_rows.append(
            {
                "path": str(signal_path.resolve()),
                "hr": row["hr"],
                "fold": row["fold"],
            }
        )

    with output_csv.open("w", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(
            destination,
            fieldnames=["path", "hr", "fold"],
        )
        writer.writeheader()
        writer.writerows(output_rows)
    return output_csv


def main():
    parser = argparse.ArgumentParser(
        description="Generate cleaned out-of-fold wavelength traces for classifier training."
    )
    parser.add_argument("--index-csv", required=True)
    parser.add_argument(
        "--checkpoint-template",
        required=True,
        help="Wavelength checkpoint path containing {fold}, numbered 1 through 4.",
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--output-csv", required=True)
    parser.add_argument(
        "--model",
        choices=("SkinHRNet", "SkinHRNet-lite"),
        default="SkinHRNet",
    )
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    generate_classifier_data(
        args.index_csv,
        args.checkpoint_template,
        args.output_dir,
        args.output_csv,
        model_name=args.model,
        device=device,
    )
    print("Out-of-fold classifier signals and index CSV created.")


if __name__ == "__main__":
    main()
