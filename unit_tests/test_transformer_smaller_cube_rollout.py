import json

import h5py
import numpy as np
import pytest
import torch

from test_transformer_smaller_cube import scripted_encoder, synthetic_field, v1_window
from transformer_smaller_cube.common import NUM_TIME, NUM_X, SEQ_LEN
from transformer_smaller_cube.index_v1_windows import main as index_main
from transformer_smaller_cube.rollout import CachedRunner, linear_rollout, main as rollout_main, transformer_rollout
from transformer_smaller_cube.train import (ModelConfig, OrderedTransformerV1, linear_predict, make_norm, predict,
                                            zero_head)
from transformer_smaller_cube.train import main as train_main


def model10(seed=0):
    torch.manual_seed(seed)
    return OrderedTransformerV1(ModelConfig(10)).eval()


def fake_ref(seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"in_mean": torch.randn(15, generator=g), "in_std": torch.rand(15, generator=g) + 0.5,
            "temporal_change_std": torch.rand(10, generator=g) * 0.01 + 0.001,
            "spatial_change_std": torch.rand(10, generator=g) * 0.05 + 0.01,
            "linear_weights": torch.randn(41, 10, generator=g) * 0.1}


def test_cached_runner_matches_full_forward():
    m = model10()
    x = torch.randn(2, 60 + 25, 15)
    with torch.no_grad():
        full = m(x)
        r = CachedRunner(m)
        out = [r.prefill(x[:, :60])]
        out += [r.step(x[:, i:i + 1]) for i in range(60, 85)]
    torch.testing.assert_close(torch.cat(out, 1), full, atol=2e-5, rtol=1e-4)


def test_zero_delta_rollout_is_persistence_and_first_token_matches_teacher_forced():
    tokens = torch.randn(3, NUM_TIME, NUM_X, 15)
    norm = make_norm(fake_ref(), 10, True, torch.device("cpu"))
    m = model10()
    zero_head(m)
    gen = transformer_rollout(m, tokens, 5, 4, 10, True, norm)
    torch.testing.assert_close(gen, tokens[:, 4:5, :, :10].expand(-1, 4, -1, -1), rtol=0, atol=0)
    m = model10(1)
    gen = transformer_rollout(m, tokens, 5, 2, 10, True, norm)
    with torch.no_grad():
        tf = predict(m, tokens.reshape(3, SEQ_LEN, 15), 10, True, norm)          # prediction j -> token j+1
    torch.testing.assert_close(gen[:, 0, 0], tf[:, 5 * NUM_X - 1], atol=2e-5, rtol=1e-4)


def test_linear_rollout_first_token_matches_teacher_forced():
    ref = fake_ref()
    tokens = torch.randn(2, NUM_TIME, NUM_X, 15)
    gen = linear_rollout(tokens[..., :10], ref["linear_weights"], 6, 3)
    tf = linear_predict(tokens.reshape(2, SEQ_LEN, 15), ref["linear_weights"], 10)    # frames 1..79
    torch.testing.assert_close(gen[:, 0, 0], tf[:, 5 * NUM_X], atol=1e-5, rtol=1e-5)
    assert gen.shape == (2, 3, NUM_X, 10)


def test_rollout_end_to_end(tmp_path):
    field, enc = tmp_path / "field", tmp_path / "enc.pt"
    scripted_encoder(enc)
    synthetic_field(field, enc)
    specs = [("3p6", 2, 3, 1), ("7p8", 10, 5, 6), ("3p6", 4, 1, 2)]
    with h5py.File(tmp_path / "eval.h5", "w") as f:
        f["data"] = np.stack([v1_window(field, *s) for s in specs])
        f["originals_all_frames"] = np.random.default_rng(0).random((3, NUM_TIME, NUM_X, 3), dtype=np.float32)
        f["originals"] = f["originals_all_frames"][:, -1]
    for name in ("eval", "train"):
        index_main(["--v1-h5", str(tmp_path / "eval.h5"), "--field-dir", str(field), "--output", str(tmp_path / f"{name}_idx"),
                    "--workers", "1", "--no-progress"])
    run = tmp_path / "run"
    train_main(["--field-dir", str(field), "--train-index", str(tmp_path / "train_idx.npz"), "--val-index", str(tmp_path / "eval_idx.npz"),
                "--output-dir", str(run), "--batch-size", "1", "--accum-steps", "1", "--val-windows", "1", "--windows-per-epoch", "1",
                "--epochs", "1", "--device", "cpu", "--no-progress", "--predict-delta", "--normalize", "--reference-windows", "3"])
    out = tmp_path / "roll"
    args = ["--checkpoint", str(run / "best.pt"), "--field-dir", str(field), "--eval-index", str(tmp_path / "eval_idx.npz"),
            "--eval-h5", str(tmp_path / "eval.h5"), "--output-dir", str(out), "--context-frames", "3", "--horizons", "4",
            "--samples", "3", "--batch-size", "2", "--bootstrap", "20", "--device", "cpu", "--no-progress"]
    rollout_main(args)
    s = json.loads((out / "summary.json").read_text())
    assert s["objective"] == "delta" and s["scaling"] == "normalized" and len(s["per_horizon"]) == 4
    assert set(s["per_horizon"][0]) == {"transformer", "linear", "latent_persistence", "true_persistence", "ceiling", "transformer_ratio"}
    assert (out / "horizon_metrics.png").is_file() and len(open(out / "per_sequence.csv").readlines()) == 1 + 3 * 4 * 5
    with pytest.raises(FileExistsError):
        rollout_main(args)


def test_rollouts_never_read_future_frames():
    tokens = torch.randn(2, NUM_TIME, NUM_X, 15)
    tokens[..., 13] = torch.arange(NUM_TIME, dtype=torch.float32)[None, :, None]   # rel_time grid
    corrupted = tokens.clone()
    corrupted[:, 7:] = torch.randn_like(corrupted[:, 7:]) * 100
    corrupted[:, 7:, :, 13] = tokens[:, 7:, :, 13]
    ref = fake_ref()
    norm = make_norm(ref, 10, True, torch.device("cpu"))
    m = model10(2)
    torch.testing.assert_close(transformer_rollout(m, tokens, 7, 5, 10, True, norm),
                               transformer_rollout(m, corrupted, 7, 5, 10, True, norm), rtol=0, atol=0)
    torch.testing.assert_close(linear_rollout(tokens[..., :10], ref["linear_weights"], 7, 5),
                               linear_rollout(corrupted[..., :10], ref["linear_weights"], 7, 5), rtol=0, atol=0)


def test_plot_results_on_committed_outputs(tmp_path):
    from pathlib import Path
    from transformer_smaller_cube.plot_results import main as plot_main
    here = Path(__file__).resolve().parents[1] / "transformer_smaller_cube"
    if not (here / "rollouts").is_dir():
        pytest.skip("no committed rollouts")
    plot_main(["--output-dir", str(tmp_path)])
    for name in ("fig1_rollout_1to79", "fig2_rollout_60to20", "fig3_ratio_to_linear", "fig4_training_curves", "fig5_headline"):
        assert (tmp_path / f"{name}.png").stat().st_size > 10_000 and (tmp_path / f"{name}.pdf").is_file()
    assert not (tmp_path / ".tmp_r79").exists()
