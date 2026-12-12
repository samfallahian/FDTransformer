"""Validate configured transformer files against independently located source frames."""

import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'unit_tests'))
sys.path.insert(0, str(ROOT / 'transformer'))
from transformer_config import load_config, resolve_path
from transformer_data_validation import validate_dataset


class TestTransformerData(unittest.TestCase):
    def test_existing_datasets(self):
        config = load_config()
        paths = config['paths']
        for stage in ('training', 'validation', 'evaluation'):
            with self.subTest(stage=stage):
                h5 = os.environ.get(f'TRANSFORMER_{stage.upper()}_H5') or resolve_path(paths[f'{stage}_h5'])
                source_key = 'evaluation_input_root' if stage == 'evaluation' else 'latent_input_root'
                source = os.environ.get(f'TRANSFORMER_{stage.upper()}_SOURCE') or resolve_path(paths[source_key])
                indices = validate_dataset(h5, source, evaluation=stage == 'evaluation')
                print(f'{stage}: checked sampled indices {indices} in {h5}')


if __name__ == '__main__':
    unittest.main()