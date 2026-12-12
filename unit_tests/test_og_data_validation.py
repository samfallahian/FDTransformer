import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from og_data_validation import (
    LATENT_COLUMNS, METADATA_COLUMNS, VELOCITY_COLUMNS,
    coverage_errors, output_files, sample_files, validate_frame,
)


class TestOGDataValidation(unittest.TestCase):
    def setUp(self):
        columns = METADATA_COLUMNS + VELOCITY_COLUMNS + LATENT_COLUMNS
        self.frame = pd.DataFrame([[1.0] * len(columns)], columns=columns)

    def test_valid_cube_and_latent(self):
        self.assertEqual([], validate_frame(self.frame, "0001.pkl.gz", True))
        self.assertEqual([], validate_frame(self.frame.drop(columns=LATENT_COLUMNS), "0001.pkl.gz"))

    def test_missing_and_reordered_features(self):
        frame = self.frame.drop(columns=[VELOCITY_COLUMNS[0], LATENT_COLUMNS[0]])
        errors = validate_frame(frame, "0001.pkl.gz", True)
        self.assertTrue(any("missing" in error for error in errors))
        self.assertTrue(any("velocity_" in error for error in errors))
        self.assertTrue(any("latent_" in error for error in errors))

    def test_invalid_values_time_and_duplicate_centroids(self):
        frame = pd.concat([self.frame, self.frame], ignore_index=True)
        frame.loc[0, VELOCITY_COLUMNS[0]] = np.inf
        errors = validate_frame(frame, "0002.pkl.gz", True)
        self.assertTrue(any("infinite" in error for error in errors))
        self.assertTrue(any("time column" in error for error in errors))
        self.assertTrue(any("duplicate centroid" in error for error in errors))

    def test_missing_files_and_source_coverage(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "output"
            source = Path(directory) / "source"
            (root / "case").mkdir(parents=True)
            (source / "other").mkdir(parents=True)
            (root / "case" / "0001.pkl.gz").touch()
            (source / "other" / "0001.pkl.gz").touch()
            errors = coverage_errors(root, output_files(root), source)
            self.assertTrue(any("source files" in error for error in errors))
            self.assertTrue(any("missing 1199" in error for error in errors))

    def test_empty_directory_and_frame(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "No .pkl.gz"):
                output_files(directory)
        self.assertEqual(["empty DataFrame"], validate_frame(pd.DataFrame(), "0001.pkl.gz"))

    def test_sample_files_is_seeded_stratified_and_switchable(self):
        root = Path("/data")
        files = [root / c / f"{t:04d}.pkl.gz" for c in ("3p6", "7p8", "10p4") for t in range(1, 1201)]
        picked, mode = sample_files(files, root, {})
        self.assertEqual(len(picked), 30)
        self.assertIn("seeded sample", mode)
        for c in ("3p6", "7p8", "10p4"):
            self.assertIn(root / c / "0001.pkl.gz", picked)
            self.assertIn(root / c / "1200.pkl.gz", picked)
        self.assertEqual(picked, sample_files(files, root, {})[0])
        self.assertNotEqual(picked, sample_files(files, root, {"OG_DATA_SEED": "1"})[0])
        self.assertEqual(len(sample_files(files, root, {"OG_DATA_SAMPLE": "5"})[0]), 5)
        self.assertEqual(sample_files(files, root, {"OG_DATA_FULL": "1"})[0], sorted(files))
        self.assertEqual(len(sample_files(files[:10], root, {})[0]), 10)
        with self.assertRaises(ValueError):
            sample_files(files, root, {"OG_DATA_SAMPLE": "0"})


if __name__ == "__main__":
    unittest.main()