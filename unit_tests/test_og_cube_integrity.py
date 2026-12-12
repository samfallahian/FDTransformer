"""Explicit, read-only checks of cube values against filtered source data.

The zero-neighbour scan uses a seeded sample of latent files stratified by case by
default (see ``og_data_validation.sample_files``); set OG_DATA_FULL=1 to scan every file.
"""

import os
import random
import sys
import unittest
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "og_data_prep"))
sys.path.insert(0, str(ROOT / "unit_tests"))
from pipeline_config import get_paths
from og_data_validation import LABELS, VELOCITY_COLUMNS, output_files, sample_files
from og_progress import progress, status


def check_zero_neighbors(source, output, mapping):
    """Check every zero velocity triplet against its mapped source coordinate."""
    values = output[VELOCITY_COLUMNS].to_numpy().reshape(len(output), 125, 3)
    rows, offsets = np.where((values == 0).all(axis=2))
    if not len(rows):
        return
    indexed_source = source.set_index(['x', 'y', 'z'], verify_integrity=True)
    indexed_mapping = mapping.set_index(['centroid_x', 'centroid_y', 'centroid_z'], verify_integrity=True)
    labels = list(product(LABELS, repeat=3))
    for row, offset in zip(rows, offsets):
        centroid = tuple(output.iloc[row][['x', 'y', 'z']])
        if centroid not in indexed_mapping.index:
            raise AssertionError(f"Missing mapping for centroid {centroid}")
        x, y, z = labels[offset]
        prefix = f'nbr_dx_{x}_dy_{y}_dz_{z}'
        coords = tuple(indexed_mapping.loc[centroid, [f'{prefix}_{axis}' for axis in 'xyz']])
        if coords not in indexed_source.index:
            raise AssertionError(f"Zero-filled missing neighbor {coords} for centroid {centroid}")
        actual = indexed_source.loc[coords, ['vx', 'vy', 'vz']].to_numpy(dtype=float)
        if not np.array_equal(actual, np.zeros(3)):
            raise AssertionError(f"Incorrect zero neighbor {coords} for centroid {centroid}: source {actual}")


def independent_cube(source, centroid):
    """Reconstruct using source grid coordinates, without the mapping or generator."""
    grid = [sorted(source[axis].unique()) for axis in 'xyz']
    indices = [grid[i].index(centroid[i]) for i in range(3)]
    if any(i < 2 or i + 2 >= len(grid[n]) for n, i in enumerate(indices)):
        raise AssertionError(f"Incomplete grid around centroid {centroid}")
    indexed = source.set_index(['x', 'y', 'z'], verify_integrity=True)
    result = []
    for dx, dy, dz in product(range(-2, 3), repeat=3):
        coord = tuple(grid[n][indices[n] + delta] for n, delta in enumerate((dx, dy, dz)))
        if coord not in indexed.index:
            raise AssertionError(f"Missing source neighbor {coord} for centroid {centroid}")
        result.extend(indexed.loc[coord, ['vx', 'vy', 'vz']].to_numpy(dtype=float))
    return np.asarray(result)


class TestCubeIntegrityHelpers(unittest.TestCase):
    def test_independent_cube_and_missing_neighbor(self):
        coords = list(product(range(5), repeat=3))
        source = pd.DataFrame([(*c, *c) for c in coords], columns=['x', 'y', 'z', 'vx', 'vy', 'vz'])
        expected = np.asarray([v for c in coords for v in c], dtype=float)
        np.testing.assert_array_equal(independent_cube(source, (2, 2, 2)), expected)
        with self.assertRaisesRegex(AssertionError, 'Missing source neighbor'):
            independent_cube(source.iloc[1:], (2, 2, 2))

    def test_zero_neighbor_must_match_source(self):
        coords = list(product(range(5), repeat=3))
        source = pd.DataFrame([(*c, 1, 2, 3) for c in coords], columns=['x', 'y', 'z', 'vx', 'vy', 'vz'])
        mapping = {'centroid_x': 2, 'centroid_y': 2, 'centroid_z': 2}
        for labels, coord in zip(product(LABELS, repeat=3), coords):
            prefix = f'nbr_dx_{labels[0]}_dy_{labels[1]}_dz_{labels[2]}'
            mapping.update({f'{prefix}_{axis}': value for axis, value in zip('xyz', coord)})
        output = pd.DataFrame([[2, 2, 2] + [1.] * 375], columns=['x', 'y', 'z'] + VELOCITY_COLUMNS)
        output.loc[0, VELOCITY_COLUMNS[:3]] = 0
        with self.assertRaisesRegex(AssertionError, 'Incorrect zero neighbor'):
            check_zero_neighbors(source, output, pd.DataFrame([mapping]))
        with self.assertRaisesRegex(AssertionError, 'Zero-filled missing neighbor'):
            check_zero_neighbors(source.iloc[1:], output, pd.DataFrame([mapping]))
        source.loc[0, ['vx', 'vy', 'vz']] = 0
        check_zero_neighbors(source, output, pd.DataFrame([mapping]))


class TestExistingCubeIntegrity(unittest.TestCase):
    def test_existing_data(self):
        paths = get_paths(os.environ.get('OG_DATA_CONFIG'))
        source_root = Path(paths['cubed_data_dir'])
        latent_root = Path(paths['final_latent_data_dir'])
        files, mode = sample_files(output_files(latent_root), latent_root)
        status(f'Zero-neighbor scan: {mode}')
        mapping = pd.read_csv(paths['cube_mapping_csv'])
        for path in progress(files, latent_root, 'Zero-neighbor scan'):
            source_path = source_root / path.relative_to(latent_root)
            self.assertTrue(source_path.is_file(), f'Missing source file: {source_path}')
            source = pd.read_pickle(source_path, compression='gzip')
            output = pd.read_pickle(path, compression='gzip')
            try:
                check_zero_neighbors(source, output, mapping)
            except AssertionError as exc:
                status(f'{path}: {exc}', 'error')
                self.fail(f'{path}: {exc}')
        status(f'Checked zero neighbors in {len(files)} latent files', 'success')

    def test_three_independent_cubes(self):
        paths = get_paths(os.environ.get('OG_DATA_CONFIG'))
        source_root = Path(paths['cubed_data_dir'])
        cube_root = Path(paths['final_cubed_data_dir'])
        latent_root = Path(paths['final_latent_data_dir'])
        files = output_files(source_root)
        rng = random.Random(20261210)
        self.assertGreaterEqual(len(files), 3)
        for path in rng.sample(files, 3):
            relative = path.relative_to(source_root)
            source = pd.read_pickle(path, compression='gzip')
            cube = pd.read_pickle(cube_root / relative, compression='gzip')
            latent = pd.read_pickle(latent_root / relative, compression='gzip')
            row = cube.iloc[rng.randrange(len(cube))]
            centroid = tuple(row[['x', 'y', 'z']])
            expected = independent_cube(source, centroid)
            np.testing.assert_array_equal(row[VELOCITY_COLUMNS].to_numpy(dtype=float), expected, err_msg=f'{path} {centroid}')
            match = latent.loc[(latent[['x', 'y', 'z']] == centroid).all(axis=1)]
            self.assertEqual(len(match), 1, f'{relative} {centroid}')
            np.testing.assert_array_equal(match.iloc[0][VELOCITY_COLUMNS].to_numpy(dtype=float), expected, err_msg=f'{relative} {centroid}')
            print(f'Verified {relative} centroid {centroid}')


if __name__ == '__main__':
    unittest.main()