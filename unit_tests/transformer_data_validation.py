"""Read-only sampled checks of transformer HDF5 files against trusted source pickles."""

import random
from pathlib import Path

import h5py
import numpy as np
import pandas as pd


X_COORDS = np.array([-49, -45, -41, -37, -33, -29, -26, -22, -18, -14, -10, -6, -2,
                     1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 49], dtype=np.float32)
LATENTS = [f'latent_{i}' for i in range(1, 48)]
ORIGINALS = ['original_vx', 'original_vy', 'original_vz']


def validate_dataset(path, source_root, evaluation=False, sample_count=3, seed=20261211):
    """Check schema and seeded samples, comparing three frames per window to source."""
    path, source_root = Path(path), Path(source_root)
    with h5py.File(path, 'r') as h5:
        missing = {'data', 'source_case', 'start_t'} - set(h5.keys())
        if missing:
            raise AssertionError(f'{path}: missing provenance or data datasets: {sorted(missing)}; '
                                 'source case and absolute start frame are required; regenerate or recover verified provenance')
        data = h5['data']
        if len(data.shape) != 4 or data.shape[0] == 0 or data.shape[1:] != (80, 26, 52):
            raise AssertionError(f'{path}: unexpected data shape {data.shape}')
        if data.dtype != np.dtype('float32'):
            raise AssertionError(f'{path}: expected float32 data, got {data.dtype}')
        n = data.shape[0]
        if h5['source_case'].shape != (n,) or h5['start_t'].shape != (n,):
            raise AssertionError(f'{path}: invalid provenance shape')
        if not np.issubdtype(h5['start_t'].dtype, np.integer):
            raise AssertionError(f'{path}: start_t must be integer')
        if 'x_coords' not in h5.attrs or not np.array_equal(h5.attrs['x_coords'], X_COORDS):
            raise AssertionError(f'{path}: invalid x_coords attribute')
        if evaluation and ('originals' not in h5 or h5['originals'].shape != (n, 26, 3)
                           or h5['originals'].dtype != np.dtype('float32')):
            raise AssertionError(f'{path}: missing or invalid evaluation originals')
        if evaluation and ('originals_all_frames' not in h5 or h5['originals_all_frames'].shape != (n, 80, 26, 3)
                           or h5['originals_all_frames'].dtype != np.dtype('float32')):
            raise AssertionError(f'{path}: missing or invalid originals_all_frames')

        indices = random.Random(seed).sample(range(n), min(sample_count, n))
        for index in indices:
            sample = data[index]
            case = h5['source_case'].asstr()[index]
            start = int(h5['start_t'][index])
            label = f'{path} sample {index}'
            if not case or Path(case).name != case or case in ('.', '..') or start < 1:
                raise AssertionError(f'{label}: invalid source location {case!r}, {start}')
            try:
                parameter = float(case.replace('p', '.'))
            except ValueError as exc:
                raise AssertionError(f'{label}: invalid source case {case!r}') from exc
            if not np.isfinite(sample).all():
                raise AssertionError(f'{label}: non-finite data')
            expected_x = np.broadcast_to(X_COORDS, (80, 26))
            if not np.array_equal(sample[:, :, 47], expected_x):
                raise AssertionError(f'{label}: incorrect x coordinates')
            if not np.all(sample[:, :, 48] == sample[0, 0, 48]) or not np.all(sample[:, :, 49] == sample[0, 0, 49]):
                raise AssertionError(f'{label}: inconsistent y/z coordinates')
            if not np.array_equal(sample[:, :, 50], np.broadcast_to(np.arange(80)[:, None], (80, 26))):
                raise AssertionError(f'{label}: incorrect relative times')
            if not np.all(sample[:, :, 51] == np.float32(parameter)):
                raise AssertionError(f'{label}: case parameter mismatch')
            y, z = sample[0, 0, 48:50]
            for offset in (0, 40, 79):
                source_path = source_root / case / f'{start + offset:04d}.pkl.gz'
                if not source_path.is_file():
                    raise AssertionError(f'{label}: missing source {source_path}')
                frame = pd.read_pickle(source_path, compression='gzip')
                line = frame[(frame['y'] == y) & (frame['z'] == z) & frame['x'].isin(X_COORDS)]
                if len(line) != 26 or line['x'].duplicated().any():
                    raise AssertionError(f'{label}: source has missing or duplicate x positions in {source_path}')
                line = line.set_index('x').loc[X_COORDS]
                expected = line[LATENTS].to_numpy(dtype=np.float32)
                if not np.isfinite(expected).all() or not np.array_equal(sample[offset, :, :47], expected):
                    raise AssertionError(f'{label}: latent mismatch in {source_path}')
                if evaluation:
                    original = line[ORIGINALS].to_numpy(dtype=np.float32)
                    if not np.isfinite(original).all() or not np.array_equal(h5['originals_all_frames'][index, offset], original):
                        raise AssertionError(f'{label}: original velocity mismatch in {source_path}')
                    if offset == 79 and not np.array_equal(h5['originals'][index], original):
                        raise AssertionError(f'{label}: original velocity mismatch in {source_path}')
        return indices