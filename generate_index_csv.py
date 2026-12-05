import argparse
import csv
from pathlib import Path

from utils import assign_subject_folds


def generate_index(manifest_path, output_csv, seed=99):
    manifest_path = Path(manifest_path)
    output_csv = Path(output_csv)
    if output_csv.exists():
        raise FileExistsError("Output index CSV already exists.")

    with manifest_path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        required = {"path", "hr", "subject_id"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Input CSV is missing columns: {sorted(missing)}")
        rows = list(reader)
    if not rows:
        raise ValueError("Input CSV contains no NumPy arrays.")

    subject_ids = [row["subject_id"] for row in rows]
    include_flags = [row.get("include", "true") for row in rows]
    fold_ids = assign_subject_folds(
        subject_ids,
        seed=seed,
        include=include_flags,
    )

    index_rows = []
    for number, (row, fold) in enumerate(zip(rows, fold_ids), start=2):
        array_path = Path(row["path"]).expanduser()
        if not array_path.is_absolute():
            array_path = manifest_path.parent / array_path
        if not array_path.is_file():
            raise FileNotFoundError(f"NumPy array missing on input row {number}.")
        try:
            heart_rate = int(row["hr"])
        except ValueError as exc:
            raise ValueError(f"Invalid HR value on input row {number}.") from exc
        index_rows.append(
            {
                "path": str(array_path.resolve()),
                "hr": heart_rate,
                "fold": fold,
            }
        )

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(
            destination,
            fieldnames=["path", "hr", "fold"],
        )
        writer.writeheader()
        writer.writerows(index_rows)
    return output_csv


def main():
    parser = argparse.ArgumentParser(
        description="Create a reproducible subject-wise four-fold index CSV."
    )
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--seed", type=int, default=99)
    args = parser.parse_args()
    generate_index(args.manifest, args.output_csv, seed=args.seed)
    print("Subject-wise index CSV created.")


if __name__ == "__main__":
    main()
