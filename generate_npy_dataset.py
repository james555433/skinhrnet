import argparse
import csv
from pathlib import Path

import numpy as np

from utils import assign_subject_folds, video_to_numpy


def generate_dataset(manifest_path, output_dir, index_csv, seed=99):
    manifest_path = Path(manifest_path)
    output_dir = Path(output_dir)
    index_csv = Path(index_csv)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError("Output directory must be empty.")
    if index_csv.exists():
        raise FileExistsError("Output index CSV already exists.")

    with manifest_path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        required = {"video_path", "hr", "subject_id"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Input CSV is missing columns: {sorted(missing)}")
        rows = list(reader)
    if not rows:
        raise ValueError("Input CSV contains no videos.")

    subject_ids = [row["subject_id"] for row in rows]
    include_flags = [row.get("include", "true") for row in rows]
    fold_ids = assign_subject_folds(
        subject_ids,
        seed=seed,
        include=include_flags,
    )
    heart_rates = []
    for number, row in enumerate(rows):
        try:
            heart_rates.append(int(row["hr"]))
        except ValueError as exc:
            raise ValueError(f"Invalid HR value on row {number + 2}.") from exc

    output_dir.mkdir(parents=True, exist_ok=True)
    index_csv.parent.mkdir(parents=True, exist_ok=True)
    index_rows = []
    for number, row in enumerate(rows):
        video_path = Path(row["video_path"]).expanduser()
        if not video_path.is_file():
            raise FileNotFoundError(f"Video missing on input row {number + 2}.")

        frames = video_to_numpy(video_path)
        npy_path = output_dir / f"video_{number:06d}.npy"
        np.save(npy_path, frames, allow_pickle=False)
        index_rows.append(
            {
                "path": str(npy_path.resolve()),
                "hr": heart_rates[number],
                "fold": fold_ids[number],
            }
        )

    with index_csv.open("w", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(
            destination,
            fieldnames=["path", "hr", "fold"],
        )
        writer.writeheader()
        writer.writerows(index_rows)
    return index_csv


def main():
    parser = argparse.ArgumentParser(
        description="Convert video recordings to NumPy arrays and create the training index CSV."
    )
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--index-csv", required=True)
    parser.add_argument("--seed", type=int, default=99)
    args = parser.parse_args()
    generate_dataset(
        args.manifest,
        args.output_dir,
        args.index_csv,
        seed=args.seed,
    )
    print("NumPy arrays and index CSV created.")


if __name__ == "__main__":
    main()
