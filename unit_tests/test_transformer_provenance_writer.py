import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'transformer'))


def load_writer(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'transformer' / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ProvenanceWriterTest(unittest.TestCase):
    def test_provenance_follows_sample_order(self):
        samples = [
            {'param_set': '2p0', 'y': 0, 'z': 0, 'start_t': 2},
            {'param_set': '1p0', 'y': 0, 'z': 0, 'start_t': 1},
            {'param_set': '2p0', 'y': 0, 'z': 0, 'start_t': 1},
        ]
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            root = Path(tmp) / 'source'
            for case in ('1p0', '2p0'):
                (root / case).mkdir(parents=True)
                for t in (1, 2, 3):
                    values = {f'latent_{i}': [float(t)] for i in range(1, 48)}
                    values.update(x=[-49], y=[0], z=[0], time=[t / 10],
                                  original_vx=[t], original_vy=[t + 10], original_vz=[t + 20])
                    pd.DataFrame(values).to_pickle(root / case / f'{t:04d}.pkl.gz', compression='gzip')

            for name in ('Ordered_010_Prepare_Dataset', 'Ordered_150_Prepare_Evaluation_Dataset'):
                with self.subTest(writer=name):
                    writer = load_writer(name)
                    output = Path(tmp) / f'{name}.h5'
                    settings = dict(INPUT_ROOT=str(root), NUM_TIME=2, NUM_X=1, X_COORDS=[-49])
                    if hasattr(writer, 'X_COORDS_ARRAY'):
                        settings['X_COORDS_ARRAY'] = np.array([-49], dtype='float32')
                    with patch.multiple(writer, **settings):
                        writer.process_and_save(samples, str(output))
                    with h5py.File(output, 'r') as f:
                        self.assertEqual(f['source_case'].asstr()[:].tolist(), ['2p0', '1p0', '2p0'])
                        self.assertEqual(f['start_t'][:].tolist(), [2, 1, 1])
                        self.assertEqual(f['start_t'].dtype.kind, 'i')
                        self.assertEqual(f['data'][:, 0, 0, 0].tolist(), [2, 1, 1])
                        if 'start_time' in f:
                            self.assertAlmostEqual(float(f['start_time'][0]), 0.2)
                        if name == 'Ordered_150_Prepare_Evaluation_Dataset':
                            self.assertEqual(f['originals_all_frames'].shape, (3, 2, 1, 3))
                            np.testing.assert_array_equal(f['originals_all_frames'][:, :, 0, 0],
                                                          [[2, 3], [1, 2], [1, 2]])
                            np.testing.assert_array_equal(f['originals_all_frames'][0, 0, 0], [2, 12, 22])
                            self.assertEqual(f['originals_all_frames'].dtype, np.dtype('float32'))
                            np.testing.assert_array_equal(f['originals'][:], f['originals_all_frames'][:, -1])

    def test_evaluation_orders_x_coordinates(self):
        writer = load_writer('Ordered_150_Prepare_Evaluation_Dataset')
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            root = Path(tmp) / 'source'
            (root / '1p0').mkdir(parents=True)
            values = {f'latent_{i}': [1., 1.] for i in range(1, 48)}
            values.update(x=[-45, -49], y=[0, 0], z=[0, 0],
                          original_vx=[2., 1.], original_vy=[4., 3.], original_vz=[6., 5.])
            pd.DataFrame(values).to_pickle(root / '1p0' / '0001.pkl.gz', compression='gzip')
            settings = dict(INPUT_ROOT=str(root), NUM_TIME=1, NUM_X=2, X_COORDS=[-49, -45],
                            X_COORDS_ARRAY=np.array([-49, -45], dtype='float32'))
            output = Path(tmp) / 'out.h5'
            with patch.multiple(writer, **settings):
                writer.process_and_save([{'param_set': '1p0', 'y': 0, 'z': 0, 'start_t': 1}], str(output))
            with h5py.File(output, 'r') as f:
                np.testing.assert_array_equal(f['originals_all_frames'][0, 0], [[1, 3, 5], [2, 4, 6]])

    def test_evaluation_rejects_missing_originals(self):
        writer = load_writer('Ordered_150_Prepare_Evaluation_Dataset')
        sample = [{'param_set': '1p0', 'y': 0, 'z': 0, 'start_t': 1}]
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            root = Path(tmp) / 'source'
            (root / '1p0').mkdir(parents=True)
            settings = dict(INPUT_ROOT=str(root), NUM_TIME=2, NUM_X=2, X_COORDS=[-49, -45],
                            X_COORDS_ARRAY=np.array([-49, -45], dtype='float32'))
            values = {f'latent_{i}': [1., 1.] for i in range(1, 48)}
            values.update(x=[-49, -45], y=[0, 0], z=[0, 0],
                          original_vx=[1., 2.], original_vy=[3., 4.], original_vz=[5., 6.])
            good = pd.DataFrame(values)
            for problem in ('missing_frame', 'unreadable_frame', 'missing_line', 'missing_x', 'missing_column', 'nan', 'inf'):
                with self.subTest(problem=problem):
                    good.to_pickle(root / '1p0' / '0001.pkl.gz', compression='gzip')
                    frame_path = root / '1p0' / '0002.pkl.gz'
                    frame = good.copy()
                    if problem == 'missing_frame':
                        frame_path.unlink(missing_ok=True)
                    elif problem == 'unreadable_frame':
                        frame_path.write_bytes(b'not a pickle')
                    else:
                        if problem == 'missing_line':
                            frame['y'] = 1
                        elif problem == 'missing_x':
                            frame = frame.iloc[:1]
                        elif problem == 'missing_column':
                            frame = frame.drop(columns='original_vx')
                        elif problem == 'nan':
                            frame.loc[0, 'original_vx'] = np.nan
                        elif problem == 'inf':
                            frame.loc[0, 'original_vx'] = np.inf
                        frame.to_pickle(frame_path, compression='gzip')
                    with patch.multiple(writer, **settings):
                        with self.assertRaisesRegex(ValueError, r'1p0.*2'):
                            writer.process_and_save(sample, str(Path(tmp) / 'out.h5'), max_workers=1)


if __name__ == '__main__':
    unittest.main()