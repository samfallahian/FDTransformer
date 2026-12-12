import json

import h5py
import numpy as np
import pytest
import torch

from transformer.compare_v1_baselines import (
    aligned_latents, check_outputs, main, metrics, sample_indices, validate_layout,
)


def test_metrics_distinguish_global_and_sequence_quantities():
    truth = np.zeros((2, 2, 3))
    pred = np.array([[[3, 4, 0], [0, 0, 0]], [[0, 0, 0], [0, 0, 12]]])
    glob, per = metrics(pred, truth)
    assert glob["global_centroid_l2"] == pytest.approx(6.5)
    assert glob["global_rmse"] == pytest.approx(6.5 / np.sqrt(3))
    assert glob["global_mae"] == pytest.approx(19 / 12)
    np.testing.assert_allclose(per["mean_vector_l2"], [2.5, 6])
    np.testing.assert_allclose(per["rmse"], [5 / np.sqrt(6), 12 / np.sqrt(6)])
    np.testing.assert_allclose(per["mae"], [7 / 6, 2])


def test_sample_selection():
    a = sample_indices(100, 10, 42)
    np.testing.assert_array_equal(a, sample_indices(100, 10, 42))
    assert len(set(a)) == 10 and np.all(a[:-1] < a[1:])
    assert not np.array_equal(a, sample_indices(100, 10, 43))
    for args in [(0, 1, 0), (5, 6, 0), (5, 0, 0), (5, 1, -1)]:
        with pytest.raises(ValueError):
            sample_indices(*args)


def test_alignment_matches_evaluator_and_previous_same_coordinate():
    batch = torch.zeros(1, 78, 52)
    batch[0, :, 0] = torch.arange(78)
    output = torch.arange(77).reshape(1, 77, 1).expand(-1, -1, 47)
    pred, previous, target = aligned_latents(batch, output)
    np.testing.assert_array_equal(pred[0, :, 0], np.arange(51, 77))
    np.testing.assert_array_equal(previous[0, :, 0], np.arange(26, 52))
    np.testing.assert_array_equal(target[0, :, 0], np.arange(52, 78))
    with pytest.raises(ValueError):
        aligned_latents(batch, output[:, :-1])
    with pytest.raises(ValueError):
        aligned_latents(batch[:, :26], output)


def test_layout_and_invalid_metrics():
    assert validate_layout((3, 2, 26, 52), (3, 26, 3)) == (3, 2)
    assert validate_layout((3, 52, 52), (3, 26, 3)) == (3, 2)
    for data, original in [((3, 1, 26, 52), (3, 26, 3)), ((3, 53, 52), (3, 26, 3)), ((3, 2, 26, 52), (2, 26, 3))]:
        with pytest.raises(ValueError):
            validate_layout(data, original)
    with pytest.raises(ValueError):
        metrics(np.zeros((1, 2, 3)), np.zeros((1, 1, 3)))
    with pytest.raises(ValueError):
        metrics(np.full((1, 2, 3), np.nan), np.zeros((1, 2, 3)))


def test_output_refuses_to_overwrite_inputs_and_existing_files(tmp_path):
    source = tmp_path / "summary.json"
    source.write_text("input")
    with pytest.raises(ValueError, match="overwrite input"):
        check_outputs(tmp_path, [source])
    with pytest.raises(FileExistsError):
        check_outputs(tmp_path, [])
    assert source.read_text() == "input"


def test_smoke_real_models(tmp_path):
    dataset = tmp_path / "evaluation.h5"
    with h5py.File(dataset, "w") as f:
        f.create_dataset("data", data=np.zeros((1, 2, 26, 52), dtype=np.float32))
        f.create_dataset("originals", data=np.zeros((1, 26, 3), dtype=np.float32))
    output = tmp_path / "comparison"
    main(["--eval-h5", str(dataset), "--output-dir", str(output), "--samples", "1"])
    summary = json.loads((output / "summary.json").read_text())
    assert summary["sample_indices"] == [0]
    assert set(summary["methods"]) == {"teacher_forced_v1", "previous_frame_persistence", "target_ae_reconstruction"}
    assert (output / "per_sequence.csv").is_file()
    assert (output / "global_metrics.png").is_file()
    assert (output / "sequence_distributions.png").is_file()