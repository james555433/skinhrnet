import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from generate_index_csv import generate_index
from utils import assign_subject_folds


class SubjectFoldTests(unittest.TestCase):
    def test_same_subject_stays_together_and_seed_is_reproducible(self):
        subjects = ["s1", "s1", "s2", "s3", "s4", "s5"]

        first = assign_subject_folds(subjects, seed=2026)
        second = assign_subject_folds(subjects, seed=2026)

        self.assertEqual(first, second)
        self.assertEqual(first[0], first[1])
        self.assertEqual(set(first), {-1, 0, 1, 2, 3})
        fold_by_subject = dict(zip(subjects, first))
        self.assertEqual(len(fold_by_subject), len(set(subjects)))
        self.assertEqual(sum(fold == -1 for fold in fold_by_subject.values()), 1)

    def test_included_flag_excludes_a_subject_from_fold_assignment(self):
        subjects = ["s1", "s2", "s3", "s4", "s5", "s6"]
        include = [True, False, True, True, True, True]

        folds = assign_subject_folds(subjects, include=include)

        self.assertEqual(folds[1], -1)
        self.assertEqual(set(fold for fold in folds if fold >= 0), {0, 1, 2, 3})

    def test_rejects_mixed_include_flags_for_one_subject(self):
        with self.assertRaisesRegex(ValueError, "share the same include flag"):
            assign_subject_folds(
                ["s1", "s1", "s2", "s3", "s4", "s5"],
                include=[True, False, True, True, True, True],
            )

    def test_generated_index_omits_subject_identifiers(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            rows = []
            for index, subject_id in enumerate(
                ("s1", "s1", "s2", "s3", "s4", "s5")
            ):
                array_path = root / f"video_{index}.npy"
                np.save(array_path, np.zeros(1, dtype=np.float32))
                rows.append(
                    {
                        "path": str(array_path),
                        "hr": 72,
                        "subject_id": subject_id,
                    }
                )

            source_csv = root / "metadata.csv"
            with source_csv.open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(
                    file,
                    fieldnames=["path", "hr", "subject_id"],
                )
                writer.writeheader()
                writer.writerows(rows)

            output_csv = root / "index.csv"
            generate_index(source_csv, output_csv, seed=7)

            with output_csv.open(newline="", encoding="utf-8") as file:
                result = list(csv.DictReader(file))
            self.assertEqual(set(result[0]), {"path", "hr", "fold"})
            self.assertEqual(result[0]["fold"], result[1]["fold"])


if __name__ == "__main__":
    unittest.main()
