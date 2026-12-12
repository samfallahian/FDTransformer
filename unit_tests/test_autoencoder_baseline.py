import numpy as np
import pytest

from performance_experiments.autoencoder_baseline import errors, sample_pairs


def test_sampling_is_unique_reproducible_and_covers_positions():
    rows, positions = sample_pairs(3, 78, 42)
    assert len(set(zip(rows, positions))) == 78
    assert set(positions) == set(range(26))
    assert np.array_equal(rows, sample_pairs(3, 78, 42)[0])
    with pytest.raises(ValueError):
        sample_pairs(3, 79, 42)


def test_error_definitions_and_invalid_values():
    actual = np.zeros((2, 3))
    metrics = errors([[3, 4, 0], [0, 0, 0]], actual)
    assert metrics["global_centroid_l2"] == pytest.approx(np.sqrt(12.5))
    assert metrics["mean_centroid_l2"] == pytest.approx(2.5)
    assert metrics["component_rmse"] == pytest.approx(np.sqrt(25 / 6))
    assert metrics["component_mae"] == pytest.approx(7 / 6)
    with pytest.raises(ValueError):
        errors([[np.nan, 0, 0]], [[0, 0, 0]])