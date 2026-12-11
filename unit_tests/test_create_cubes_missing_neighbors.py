import importlib
import multiprocessing
import os
import subprocess
import sys
import tempfile
import types
import unittest
from concurrent.futures import Future
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "og_data_prep"))
try:
    cubes = importlib.import_module("Ordered_060_Create_Cubes_Per_Line")
except ModuleNotFoundError as error:
    if error.name != "tqdm":
        raise
    tqdm = types.ModuleType("tqdm")
    tqdm.tqdm = lambda iterable, **kwargs: iterable
    sys.modules["tqdm"] = tqdm
    try:
        cubes = importlib.import_module("Ordered_060_Create_Cubes_Per_Line")
    finally:
        del sys.modules["tqdm"]


class TestMissingNeighbors(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.input = self.root / "input.pkl.gz"
        self.output = self.root / "output" / "cube.pkl.gz"
        self.map = self.root / "map.csv"
        pd.DataFrame([{
            "centroid_x": 1, "centroid_y": 2, "centroid_z": 3,
            "nbr_test_x": 4, "nbr_test_y": 5, "nbr_test_z": 6,
        }]).to_csv(self.map, index=False)
        cubes.init_worker(self.map)

    def write_input(self, include_neighbor):
        rows = [{"x": 1, "y": 2, "z": 3, "vx": 1., "vy": 2., "vz": 3.}]
        if include_neighbor:
            rows.append({"x": 4, "y": 5, "z": 6, "vx": 0., "vy": 5., "vz": 6.})
        pd.DataFrame(rows).to_pickle(self.input, compression="gzip")

    def test_missing_neighbor_is_fatal_and_does_not_write_output(self):
        self.write_input(False)
        with self.assertRaises(ValueError) as error:
            cubes.process_file_task(self.input, self.output)
        self.assertEqual(str(error.exception),
                         "MISSING DATA FOR CUBE CREATION, check source velocity and positional data for consistency. "
                         f"Missing neighbor (4, 5, 6) for centroid (1, 2, 3) in {self.input}")
        self.assertFalse(self.output.exists())

    def test_existing_neighbor_including_zero_velocity(self):
        self.write_input(True)
        self.assertIs(cubes.process_file_task(self.input, self.output), True)
        result = pd.read_pickle(self.output, compression="gzip")
        self.assertEqual(result[["velocity_test_x", "velocity_test_y", "velocity_test_z"]].iloc[0].tolist(),
                         [0., 5., 6.])

    def test_other_processing_errors_propagate(self):
        with self.assertRaisesRegex(RuntimeError, "Error processing"):
            cubes.process_file_task(self.input, self.output)

    def test_main_propagates_worker_failure(self):
        self.write_input(False)
        args = ["script", "--input_root", str(self.root), "--map_path", str(self.map),
                "--output_root", str(self.root / "output"), "--workers", "1"]
        executor = cubes.ProcessPoolExecutor
        def fork_executor(**kwargs):
            return executor(mp_context=multiprocessing.get_context("fork"), **kwargs)

        with patch.object(sys, "argv", args), patch.object(cubes, "ProcessPoolExecutor", fork_executor), \
                self.assertRaises(ValueError):
            cubes.main()
        self.assertFalse((self.root / "output" / "input.pkl.gz").exists())

    def test_failure_cancels_queued_tasks_without_waiting(self):
        self.write_input(False)
        failed = Future()
        failed.set_exception(cubes.MissingNeighborError("missing"))
        executor = MagicMock()
        executor.submit.return_value = failed
        args = ["script", "--input_root", str(self.root), "--map_path", str(self.map),
                "--output_root", str(self.root / "output"), "--workers", "1"]
        with patch.object(sys, "argv", args), patch.object(cubes, "ProcessPoolExecutor", return_value=executor), \
                patch.object(cubes, "as_completed", return_value=[failed]), \
                self.assertRaises(cubes.MissingNeighborError):
            cubes.main()
        executor.shutdown.assert_called_once_with(wait=False, cancel_futures=True)

    def test_cli_exits_nonzero_with_required_message(self):
        self.write_input(False)
        (self.root / "tqdm.py").write_text("def tqdm(iterable, **kwargs):\n    return iterable\n")
        env = os.environ.copy()
        env["PYTHONPATH"] = str(self.root) + os.pathsep + env.get("PYTHONPATH", "")
        result = subprocess.run(
            [sys.executable, str(PROJECT_ROOT / "og_data_prep" / "Ordered_060_Create_Cubes_Per_Line.py"),
             "--input_root", str(self.root), "--map_path", str(self.map),
             "--output_root", str(self.root / "output"), "--workers", "1"],
            capture_output=True, text=True, env=env, timeout=30,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("MISSING DATA FOR CUBE CREATION, check source velocity and positional data for consistency.",
                      result.stderr)


if __name__ == "__main__":
    unittest.main()