import argparse
import csv
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, TensorDataset

from classification import TrueClassifier


FOLD_COUNT = 4
EPOCHS = 150
TRAIN_BATCH_SIZE = 25
VALIDATION_BATCH_SIZE = 50
LEARNING_RATE = 0.001


def load_classifier_data(index_csv):
    index_csv = Path(index_csv)
    with index_csv.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        required = {"path", "hr", "fold"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Input CSV is missing columns: {sorted(missing)}")
        rows = list(reader)
    if not rows:
        raise ValueError("Classifier index CSV contains no signals.")

    signals = []
    labels = []
    folds = []
    for row_number, row in enumerate(rows, start=2):
        try:
            heart_rate = int(row["hr"])
            fold = int(row["fold"])
        except ValueError as exc:
            raise ValueError(f"Invalid HR or fold on input row {row_number}.") from exc
        if heart_rate < 0:
            raise ValueError(f"HR must be non-negative on input row {row_number}.")
        if fold not in {-1, 0, 1, 2, 3}:
            raise ValueError(f"Unsupported fold on input row {row_number}.")
        signal_path = Path(row["path"]).expanduser()
        if not signal_path.is_absolute():
            signal_path = index_csv.parent / signal_path
        if not signal_path.is_file():
            raise FileNotFoundError(f"Signal missing on input row {row_number}.")
        signal = np.load(signal_path, allow_pickle=False)
        if signal.shape != (450,) or not np.isfinite(signal).all():
            raise ValueError(
                f"Classifier signal must have 450 finite values on row {row_number}."
            )
        signals.append(signal.astype(np.float32))
        labels.append(1 if heart_rate == 0 else 0)
        folds.append(fold)

    return (
        torch.from_numpy(np.stack(signals)),
        torch.tensor(labels, dtype=torch.long),
        np.asarray(folds, dtype=np.int64),
    )


def train_fold(signals, labels, folds, validation_fold, save_prefix, device):
    train_mask = (folds >= 0) & (folds != validation_fold)
    validation_mask = folds == validation_fold
    if not train_mask.any() or not validation_mask.any():
        raise ValueError(f"Fold {validation_fold} has no train or validation rows.")

    train_signals = signals[torch.from_numpy(train_mask)]
    train_labels = labels[torch.from_numpy(train_mask)]
    validation_signals = signals[torch.from_numpy(validation_mask)]
    validation_labels = labels[torch.from_numpy(validation_mask)]

    class_counts = torch.bincount(train_labels, minlength=2).to(device)
    if torch.any(class_counts == 0):
        raise ValueError(
            f"Training fold {validation_fold} must contain both classifier classes."
        )
    class_weights = class_counts.sum() / (2 * class_counts)
    loss_function = nn.CrossEntropyLoss(weight=class_weights)
    model = TrueClassifier().to(device)
    optimizer = optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=1e-5,
    )
    scheduler = ReduceLROnPlateau(optimizer, "min", patience=5)
    train_loader = DataLoader(
        TensorDataset(train_signals, train_labels),
        batch_size=TRAIN_BATCH_SIZE,
        shuffle=True,
        num_workers=1,
    )
    validation_loader = DataLoader(
        TensorDataset(validation_signals, validation_labels),
        batch_size=VALIDATION_BATCH_SIZE,
        shuffle=False,
        num_workers=1,
    )
    checkpoint_path = Path(f"{save_prefix}_{validation_fold + 1}_leastloss.pth")
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    best_loss = float("inf")

    for epoch in range(EPOCHS):
        model.train()
        for batch_signals, batch_labels in train_loader:
            batch_signals = batch_signals.to(device)
            batch_labels = batch_labels.to(device)
            optimizer.zero_grad()
            loss = loss_function(model(batch_signals), batch_labels)
            loss.backward()
            optimizer.step()

        model.eval()
        total_loss = 0.0
        total_count = 0
        with torch.inference_mode():
            for batch_signals, batch_labels in validation_loader:
                batch_signals = batch_signals.to(device)
                batch_labels = batch_labels.to(device)
                loss = loss_function(model(batch_signals), batch_labels)
                total_loss += loss.item() * batch_signals.size(0)
                total_count += batch_signals.size(0)
        validation_loss = total_loss / total_count
        scheduler.step(validation_loss)
        if validation_loss < best_loss:
            torch.save(model.state_dict(), checkpoint_path)
            best_loss = validation_loss
        print(
            f"Fold {validation_fold + 1}, epoch {epoch + 1}/{EPOCHS}, "
            f"validation loss {validation_loss:.6f}"
        )

    return checkpoint_path


def train_classifier(index_csv, save_prefix, device=None):
    device = device or torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    signals, labels, folds = load_classifier_data(index_csv)
    if not np.isin(folds, [-1, 0, 1, 2, 3]).all():
        raise ValueError("Classifier folds must be -1 or between 0 and 3.")
    return [
        train_fold(signals, labels, folds, fold, save_prefix, device)
        for fold in range(FOLD_COUNT)
    ]


def main():
    parser = argparse.ArgumentParser(
        description="Train the two-class classifier on cleaned out-of-fold wavelength signals."
    )
    parser.add_argument("--index-csv", required=True)
    parser.add_argument("--save-prefix", default="./classifier")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    train_classifier(args.index_csv, args.save_prefix, device=device)


if __name__ == "__main__":
    main()
