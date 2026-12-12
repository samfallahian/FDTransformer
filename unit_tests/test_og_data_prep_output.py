"""Check the configured existing OG data files.

File coverage (every expected frame present and correctly named) is always checked in
full: it only lists directories. Reading and validating file contents uses a seeded
sample stratified by case by default (see ``og_data_validation.sample_files``); set
OG_DATA_FULL=1 to read every file (~12,000 files, slow).
"""

import os
import sys
import unittest
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "og_data_prep"))
sys.path.insert(0, str(PROJECT_ROOT / "unit_tests"))
from pipeline_config import get_paths
from og_data_validation import coverage_errors, output_files, sample_files, validate_frame
from og_progress import progress, status


class TestOGDataPrepOutput(unittest.TestCase):
    def test_existing_outputs(self):
        stage = os.environ.get("OG_DATA_STAGE", "latent")
        self.assertIn(stage, ("cube", "latent"), "OG_DATA_STAGE must be cube or latent")
        paths = get_paths(os.environ.get("OG_DATA_CONFIG"))
        key = "final_cubed_data_dir" if stage == "cube" else "final_latent_data_dir"
        source_key = "cubed_data_dir" if stage == "cube" else "final_cubed_data_dir"
        self.assertTrue(paths[key], f"Missing configuration key: {key}")
        root = Path(paths[key])
        files = output_files(root)
        errors = coverage_errors(root, files, paths[source_key])
        for error in errors:
            status(error, "error")
        scan, mode = sample_files(files, root)
        status(f"{stage.capitalize()} structure scan: {mode}")
        for path in progress(scan, root, f"{stage.capitalize()} structure scan"):
            try:
                frame = pd.read_pickle(path, compression="gzip")
                problems = validate_frame(frame, path, require_latent=stage == "latent")
            except Exception as exc:
                problems = [f"cannot read file: {exc}"]
            for problem in problems:
                status(f"{path}: {problem}", "error")
            errors.extend(f"{path}: {problem}" for problem in problems)
        self.assertFalse(errors, "\n" + "\n".join(errors))
        status(f"Coverage checked for {len(files)} files; contents validated for {len(scan)} {stage} files in {root}", "success")


if __name__ == "__main__":
    unittest.main()