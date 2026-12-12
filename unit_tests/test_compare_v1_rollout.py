import json

import h5py
import numpy as np
import pytest
import torch

from transformer.compare_v1_rollout import CONTEXT, LATENT_DIM, NUM_X, main, rollout


def window(n=1):
    data = torch.zeros(n, 80, NUM_X, 52)
    data[:, :, :, 50] = torch.arange(80)[None, :, None]
    data[:, :, :, 47] = torch.arange(NUM_X)[None, None, :]
    data[:, :, :, 51] = 7
    data[:, :CONTEXT, :, 0] = 2
    return data


class NextToken(torch.nn.Module):
    def forward(self, sequence):
        return sequence[:, :, :LATENT_DIM] + 1


def test_autoregressive_alignment_and_metadata():
    data = window()
    seen = []

    class Recorder(NextToken):
        def forward(self, sequence):
            if sequence.shape[1] in (1560, 1561, 1586, 1587):
                seen.append(sequence.clone())
            return super().forward(sequence)

    result = rollout(Recorder(), data[:, :60], horizons=2)
    torch.testing.assert_close(result[0, :, 0], torch.arange(3, 55, dtype=torch.float32))
    assert seen[0].shape[1] == 1560
    assert seen[1][0, -1, 0] == 3
    assert seen[1][0, -1, 47] == 0 and seen[1][0, -1, 50] == 60
    assert seen[2][0, -1, 47] == 25 and seen[2][0, -1, 50] == 60
    assert seen[3][0, -1, 47] == 0 and seen[3][0, -1, 50] == 61
    assert seen[3][0, -1, 51] == 7


def test_no_future_leakage_and_validation():
    first = window()
    second = first.clone()
    second[:, 60:] = 9999
    a = rollout(NextToken(), first[:, :60], 1)
    b = rollout(NextToken(), second[:, :60], 1)
    torch.testing.assert_close(a, b)
    with pytest.raises(ValueError, match="relative time"):
        rollout(NextToken(), torch.zeros_like(first[:, :60]), 1)
    bad = first[:, :60].clone()
    bad[:, 1, :, 47] += 1
    with pytest.raises(ValueError, match="coordinates"):
        rollout(NextToken(), bad, 1)


def test_short_context_long_horizon_and_limits():
    data = window()
    data[:, :2, :, 0] = 2
    seen = []

    class Recorder(NextToken):
        def forward(self, sequence):
            if sequence.shape[1] in (52, 53, 78):
                seen.append(sequence.clone())
            return super().forward(sequence)

    result = rollout(Recorder(), data[:, :2], horizons=78)
    assert result.shape == (1, 78 * NUM_X, LATENT_DIM)
    assert seen[1][0, -1, 50] == 2
    assert seen[2][0, -1, 50] == 2
    assert seen[2][0, -1, 47] == 25
    changed = data.clone()
    changed[:, 2:] = 9999
    torch.testing.assert_close(result[:, :NUM_X], rollout(NextToken(), changed[:, :2], 1))
    for context, horizons in ((0, 1), (80, 1), (2, 79), (2, 0)):
        with pytest.raises(ValueError):
            rollout(NextToken(), data[:, :context], horizons)


def test_short_context_pipeline(tmp_path, monkeypatch):
    data = window(3).numpy()
    data[:, 2:, :, 0] = np.arange(78)[None, :, None] + 10
    source = tmp_path / "eval.h5"
    originals = np.zeros((3, 80, NUM_X, 3), dtype=np.float32)
    originals[:, 2:, :, 0] = np.arange(78)[None, :, None]
    with h5py.File(source, "w") as f:
        f["data"] = data
        f["originals"] = originals[:, -1]
        f["originals_all_frames"] = originals
    checkpoint, decoder = tmp_path / "model.pt", tmp_path / "decoder.pt"
    checkpoint.touch()
    decoder.touch()
    batches = []
    def load(*args):
        class Model(NextToken):
            def forward(self, sequence):
                batches.append(sequence.shape[0])
                return super().forward(sequence)
        return Model()
    monkeypatch.setattr("transformer.compare_v1_rollout.load_transformer", load)
    monkeypatch.setattr(torch.jit, "load", lambda *a, **k: NextToken())
    monkeypatch.setattr("transformer.compare_v1_rollout.decode", lambda ae, latents, converter: latents[:, :, :3].cpu().numpy())
    output = tmp_path / "out"
    main(["--eval-h5", str(source), "--transformer-checkpoint", str(checkpoint), "--decoder", str(decoder), "--output-dir", str(output), "--samples", "3", "--batch-size", "2", "--context-frames", "2", "--horizons", "21"])
    summary = json.loads((output / "summary.json").read_text())
    assert summary["context_frames"] == 2
    assert len(summary["per_horizon_vs_physical_original"]) == 21
    assert summary["per_horizon_vs_physical_original"][20]["decoded_target"]["global_centroid_l2"] == pytest.approx(10)
    assert summary["per_horizon_vs_physical_original"][20]["fixed_persistence"]["global_centroid_l2"] == pytest.approx(18)
    assert set(batches) == {1, 2}
    assert len((output / "per_sequence.csv").read_text().splitlines()) == 64


@pytest.mark.parametrize("context,horizons", [(0, 1), (80, 1), (60, 21), (2, 0), (2, 79)])
def test_invalid_cli_limits(tmp_path, context, horizons):
    with pytest.raises(ValueError, match="fit 80"):
        main(["--eval-h5", str(tmp_path / "missing"), "--output-dir", str(tmp_path / "out"),
              "--context-frames", str(context), "--horizons", str(horizons)])


def test_pipeline_alignment_and_final_original(tmp_path, monkeypatch):
    data = window(2).numpy()
    data[:, 60:, :, 0] = np.arange(20)[None, :, None] + 10
    source = tmp_path / "eval.h5"
    with h5py.File(source, "w") as f:
        f["data"] = data
        f["originals"] = np.zeros((2, NUM_X, 3), dtype=np.float32)
        originals = np.zeros((2, 80, NUM_X, 3), dtype=np.float32)
        originals[:, 60:79, :, 0] = 4
        f["originals_all_frames"] = originals
    checkpoint, decoder = tmp_path / "model.pt", tmp_path / "decoder.pt"
    checkpoint.touch()
    decoder.touch()
    monkeypatch.setattr("transformer.compare_v1_rollout.load_transformer", lambda *a: NextToken())
    monkeypatch.setattr(torch.jit, "load", lambda *a, **k: NextToken())
    monkeypatch.setattr("transformer.compare_v1_rollout.decode", lambda ae, latents, converter: latents[:, :, :3].cpu().numpy())
    output = tmp_path / "out"
    main(["--eval-h5", str(source), "--transformer-checkpoint", str(checkpoint), "--decoder", str(decoder), "--output-dir", str(output), "--samples", "2"])
    summary = json.loads((output / "summary.json").read_text())
    assert summary["sample_indices"] == [0, 1]
    assert len(summary["per_horizon_vs_physical_original"]) == 20
    assert summary["per_horizon_vs_physical_original"][0]["fixed_persistence"]["global_centroid_l2"] == pytest.approx(2)
    assert summary["per_horizon_vs_physical_original"][0]["decoded_target"]["global_centroid_l2"] == pytest.approx(6)
    assert summary["per_horizon_vs_physical_original"][19]["decoded_target"]["global_centroid_l2"] == pytest.approx(29)
    assert len((output / "per_sequence.csv").read_text().splitlines()) == 41
    assert (output / "horizon_metrics.png").exists()


def test_real_model_one_frame_smoke(tmp_path):
    source = tmp_path / "eval.h5"
    with h5py.File(source, "w") as f:
        f["data"] = window().numpy()
        f["originals"] = np.zeros((1, NUM_X, 3), dtype=np.float32)
        f["originals_all_frames"] = np.zeros((1, 80, NUM_X, 3), dtype=np.float32)
    output = tmp_path / "real"
    main(["--eval-h5", str(source), "--output-dir", str(output), "--samples", "1", "--context-frames", "2", "--horizons", "1"])
    summary = json.loads((output / "summary.json").read_text())
    assert summary["context_frames"] == 2
    assert len(summary["per_horizon_vs_physical_original"]) == 1


def test_missing_all_frame_originals_fails_before_model_load(tmp_path):
    source = tmp_path / "eval.h5"
    with h5py.File(source, "w") as f:
        f["data"] = window().numpy()
        f["originals"] = np.zeros((1, NUM_X, 3), dtype=np.float32)
    with pytest.raises(ValueError, match="originals_all_frames"):
        main(["--eval-h5", str(source), "--output-dir", str(tmp_path / "out"), "--samples", "1"])