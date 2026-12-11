"""Tests for dataset scan progress reporting."""

import io
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from og_progress import progress, status


class TestProgress(unittest.TestCase):
    def test_progress_reports_files_and_completion(self):
        root = Path('/data')
        files = [root / 'case' / '0001.pkl.gz', root / 'case' / '0002.pkl.gz']
        stream = io.StringIO()
        with patch('sys.stderr', stream):
            self.assertEqual(list(progress(files, root, 'Scan')), files)
            status('Finished', 'success')
        output = stream.getvalue()
        self.assertIn('checking 2 files', output)
        self.assertIn('case/0002.pkl.gz', output)
        self.assertIn('2/2', output)
        self.assertIn('Finished', output)
        self.assertNotIn('\033[', output)

    def test_status_uses_color_on_terminal(self):
        stream = io.StringIO()
        with patch.object(stream, 'isatty', return_value=True), patch('sys.stderr', stream):
            status('Failed', 'error')
        self.assertIn('\033[31mFailed\033[0m', stream.getvalue())


if __name__ == '__main__':
    unittest.main()