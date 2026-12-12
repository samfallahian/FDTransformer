import unittest

import pandas as pd

from performance_experiments.plot_rollout_whiskers import select_data, select_horizons


class TestSelectData(unittest.TestCase):
    def setUp(self):
        self.data = pd.DataFrame([(h, s) for h in range(1, 4) for s in range(10)],
                                 columns=["horizon", "sample_index"])

    def test_seeded_selection_is_paired_across_horizons(self):
        selected = select_data(self.data, [1, 2, 3], 4, 42)
        self.assertEqual(len(selected), 12)
        self.assertEqual(selected.sample_index.nunique(), 4)
        self.assertTrue(selected.equals(select_data(self.data, [1, 2, 3], 4, 42)))
        self.assertEqual(selected.groupby("sample_index").horizon.nunique().tolist(), [3] * 4)

    def test_incomplete_or_duplicate_horizons_are_rejected(self):
        for data in (self.data.iloc[1:], pd.concat([self.data, self.data.iloc[[0]]])):
            with self.subTest(rows=len(data)), self.assertRaises(ValueError):
                select_data(data, [1, 2, 3], 4)

    def test_invalid_sample_count(self):
        for count in (0, 11):
            with self.subTest(count=count), self.assertRaises(ValueError):
                select_data(self.data, [1, 2, 3], count)

    def test_horizon_ranges(self):
        self.assertEqual(select_horizons(self.data, True, 2, 3), [2, 3])
        for args in ((False, 1, None), (True, 3, 2), (True, 4, 5)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                select_horizons(self.data, *args)


if __name__ == "__main__":
    unittest.main()