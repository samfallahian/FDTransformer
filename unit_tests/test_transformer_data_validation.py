"""Small, reproducible fixtures for transformer dataset validation."""

import sys
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'unit_tests'))
from transformer_data_validation import LATENTS, ORIGINALS, X_COORDS, validate_dataset


class TestTransformerDataValidation(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=ROOT)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.path = self.root / 'samples.h5'
        case_dir = self.root / '8p4'
        case_dir.mkdir()
        sample = np.zeros((80, 26, 52), dtype=np.float32)
        sample[:, :, 47] = X_COORDS
        sample[:, :, 48] = 3
        sample[:, :, 49] = 2
        sample[:, :, 50] = np.arange(80)[:, None]
        sample[:, :, 51] = 8.4
        originals = np.zeros((26, 3), dtype=np.float32)
        for offset in (0, 40, 79):
            values = np.arange(26 * 47, dtype=np.float32).reshape(26, 47) + offset
            sample[offset, :, :47] = values
            frame = pd.DataFrame(values, columns=LATENTS)
            frame['x'], frame['y'], frame['z'] = X_COORDS, 3, 2
            for i, column in enumerate(ORIGINALS):
                frame[column] = X_COORDS + i
                originals[:, i] = X_COORDS + i
            frame.sample(frac=1, random_state=4).to_pickle(case_dir / f'{10 + offset:04d}.pkl.gz')
        with h5py.File(self.path, 'w') as h5:
            h5.create_dataset('data', data=sample[None])
            h5.create_dataset('source_case', data=['8p4'], dtype=h5py.string_dtype())
            h5.create_dataset('start_t', data=[10])
            h5.create_dataset('originals', data=originals[None])
            h5.create_dataset('originals_all_frames', data=np.broadcast_to(originals, (1, 80, 26, 3)))
            h5.attrs['x_coords'] = X_COORDS

    def test_valid_training_and_evaluation(self):
        self.assertEqual(validate_dataset(self.path, self.root), [0])
        self.assertEqual(validate_dataset(self.path, self.root, evaluation=True), [0])

    def test_missing_provenance(self):
        with h5py.File(self.path, 'a') as h5:
            del h5['start_t']
        with self.assertRaisesRegex(AssertionError, 'missing provenance'):
            validate_dataset(self.path, self.root)

    def test_wrong_latent(self):
        with h5py.File(self.path, 'a') as h5:
            h5['data'][0, 40, 3, 0] += 1
        with self.assertRaisesRegex(AssertionError, 'latent mismatch'):
            validate_dataset(self.path, self.root)

    def test_wrong_original(self):
        with h5py.File(self.path, 'a') as h5:
            h5['originals'][0, 0, 0] += 1
        with self.assertRaisesRegex(AssertionError, 'original velocity mismatch'):
            validate_dataset(self.path, self.root, evaluation=True)

    def test_wrong_intermediate_original(self):
        with h5py.File(self.path, 'a') as h5:
            h5['originals_all_frames'][0, 40, 0, 0] += 1
        with self.assertRaisesRegex(AssertionError, 'original velocity mismatch'):
            validate_dataset(self.path, self.root, evaluation=True)

    def test_wrong_coordinates(self):
        with h5py.File(self.path, 'a') as h5:
            h5['data'][0, 20, 0, 47] = 0
        with self.assertRaisesRegex(AssertionError, 'incorrect x coordinates'):
            validate_dataset(self.path, self.root)

    def test_wrong_start_frame(self):
        with h5py.File(self.path, 'a') as h5:
            h5['start_t'][0] = 11
        with self.assertRaisesRegex(AssertionError, 'missing source'):
            validate_dataset(self.path, self.root)

    def test_duplicate_source_position(self):
        path = self.root / '8p4' / '0010.pkl.gz'
        frame = pd.read_pickle(path)
        pd.concat([frame, frame.iloc[[0]]]).to_pickle(path)
        with self.assertRaisesRegex(AssertionError, 'missing or duplicate x'):
            validate_dataset(self.path, self.root)


if __name__ == '__main__':
    unittest.main()