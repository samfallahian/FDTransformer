import json

import numpy as np
import pandas as pd
import pytest
import torch

from encoder_smaller_cube.build_dataset import main as build_main, plan_files
from encoder_smaller_cube.cube_columns import CENTER_INDEX, INPUT_DIM, SMALL_CUBE_COLUMNS
from encoder_smaller_cube.models import SmallCubeAttentionSE
from encoder_smaller_cube.compare_encoders import main as compare_main
from encoder_smaller_cube.cube_columns import FULL_CUBE_COLUMNS, INNER_IN_FULL
from encoder_smaller_cube.metrics import CONVERTER, centre_metrics, point_metrics
from encoder_smaller_cube.train import lr_factor, main as train_main
from performance_experiments.autoencoder_baseline import errors

OFFSETS = ("m2", "m1", "0", "p1", "p2")
ALL_COLUMNS = [f"velocity_dx_{dx}_dy_{dy}_dz_{dz}_{c}"
               for dx in OFFSETS for dy in OFFSETS for dz in OFFSETS for c in "xyz"]


def test_small_cube_columns_are_inner_ordered_subset():
    assert INPUT_DIM == 81 and len(set(SMALL_CUBE_COLUMNS)) == 81
    positions = [ALL_COLUMNS.index(c) for c in SMALL_CUBE_COLUMNS]
    assert positions == sorted(positions)
    assert all("m2" not in c and "p2" not in c for c in SMALL_CUBE_COLUMNS)
    assert SMALL_CUBE_COLUMNS[CENTER_INDEX:CENTER_INDEX + 3] == tuple(f"velocity_dx_0_dy_0_dz_0_{c}" for c in "xyz")


def test_plan_files_disjoint_and_limits():
    files = list(range(10))
    train, val = plan_files(files, 250, 150, 100, 1)
    assert len(train) == 3 and len(val) == 2 and not set(train) & set(val)
    assert plan_files(files, 250, 150, 100, 1) == (train, val)
    with pytest.raises(ValueError):
        plan_files(files, 1000, 100, 100, 1)


def fake_sources(root, n_files=6, rows=40):
    rng = np.random.default_rng(0)
    for i in range(n_files):
        d = root / ("3p6" if i % 2 else "5p2")
        d.mkdir(parents=True, exist_ok=True)
        df = pd.DataFrame(rng.random((rows, len(ALL_COLUMNS)), dtype=np.float32), columns=ALL_COLUMNS)
        for j in range(1, 48):
            df[f"latent_{j}"] = rng.random(rows, dtype=np.float32)
        for c in "xyz":
            df[f"original_v{c}"] = CONVERTER.unconvert(df[f"velocity_dx_0_dy_0_dz_0_{c}"].to_numpy(np.float64))
        df.insert(0, "time", float(i))
        for k, c in enumerate("xyz"):
            df.insert(k, c, np.arange(rows) + 1000 * k)
        df.to_pickle(d / f"{i:04d}.pkl.gz", compression="gzip")


def test_build_and_train_end_to_end(tmp_path):
    src, data, run = tmp_path / "src", tmp_path / "data", tmp_path / "run"
    fake_sources(src)
    build_main(["--source-root", str(src), "--output-dir", str(data), "--train-rows", "50",
                "--val-rows", "30", "--rows-per-file", "20", "--workers", "1"])
    manifest = json.loads((data / "manifest.json").read_text())
    tr, va = np.load(data / "train_small_cube.npz"), np.load(data / "val_small_cube.npz")
    assert tr["cubes"].shape == (50, 81) and va["cubes"].shape == (30, 81)
    assert not set(tr["source_files"]) & set(va["source_files"])
    # Values match the source rows they claim to come from
    df = pd.read_pickle(src / tr["source_files"][tr["file_id"][0]], compression="gzip")
    np.testing.assert_array_equal(tr["cubes"][0], df.iloc[tr["row"][0]][list(SMALL_CUBE_COLUMNS)].to_numpy(np.float32))
    assert manifest["train"]["rows"] == 50
    with pytest.raises(FileExistsError):
        build_main(["--source-root", str(src), "--output-dir", str(data), "--workers", "1"])

    train_main(["--data-dir", str(data), "--output-dir", str(run), "--epochs", "2", "--batch-size", "16", "--device", "cpu"])
    summary = json.loads((run / "summary.json").read_text())
    assert summary["latent_dim"] == 10 and summary["compression_ratio"] == pytest.approx(8.1)
    assert summary["warm_start"] is None
    for split in ("train", "validation"):
        for group in ("centre_m_per_s", "inner_27_points_m_per_s"):
            assert set(summary["metrics"][split][group]) == {"global_centroid_l2", "mean_centroid_l2", "component_rmse", "component_mae"}
    scripted = torch.jit.load(str(run / "best_scripted.pt"))
    x = torch.from_numpy(va["cubes"][:4])
    assert scripted.encode(x).shape == (4, 10)
    assert scripted.decode(scripted.encode(x)).shape == (4, 81)
    with pytest.raises(FileExistsError):
        train_main(["--data-dir", str(data), "--output-dir", str(run), "--epochs", "1"])

    # Warm start: starting metrics equal the source run's final validation metrics
    warm = tmp_path / "warm"
    train_main(["--data-dir", str(data), "--output-dir", str(warm), "--init-from", str(run / "best.pt"), "--epochs", "1",
                "--batch-size", "16", "--device", "cpu", "--lr", "1e-3", "--scheduler", "cosine", "--dropout", "0"])
    ws = json.loads((warm / "summary.json").read_text())["warm_start"]
    assert ws["init_epoch"] == torch.load(run / "best.pt", weights_only=True)["epoch"]
    assert ws["validation_metrics_at_start"]["loss"] == pytest.approx(summary["metrics"]["validation"]["loss"], rel=1e-5)
    with pytest.raises(ValueError, match="conflicts"):
        train_main(["--data-dir", str(data), "--output-dir", str(tmp_path / "bad"), "--init-from", str(run / "best.pt"),
                    "--latent-dim", "8", "--epochs", "1"])

    # Comparison with a stand-in v1 decoder (47 -> 375)
    class FakeV1(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(47, 375)

        @torch.jit.export
        def decode(self, z):
            return self.lin(z)

        def forward(self, z):
            return self.decode(z)

    v1 = tmp_path / "v1.pt"
    torch.jit.script(FakeV1()).save(str(v1))
    cmp_dir = tmp_path / "cmp"
    compare_main(["--data-dir", str(data), "--source-root", str(src), "--v2-model", str(run / "best_scripted.pt"),
                  "--v1-model", str(v1), "--output-dir", str(cmp_dir), "--workers", "1"])
    cmp = json.loads((cmp_dir / "summary.json").read_text())
    assert cmp["samples"] == 30 and cmp["max_abs_unconverted_centre_minus_original_m_per_s"] < 1e-6
    assert set(cmp["results"]) == {"v1_5x5x5_latent47", "v2_3x3x3_latent10"}
    with pytest.raises(FileExistsError):
        compare_main(["--data-dir", str(data), "--source-root", str(src), "--v2-model", str(run / "best_scripted.pt"),
                      "--v1-model", str(v1), "--output-dir", str(cmp_dir), "--workers", "1"])


def test_metrics_reuse_project_definitions():
    rng = np.random.default_rng(1)
    truth, pred = rng.random((7, 81)), rng.random((7, 81))
    ms = lambda v: CONVERTER.unconvert(v)
    assert centre_metrics(pred, truth, CENTER_INDEX) == errors(ms(pred[:, CENTER_INDEX:CENTER_INDEX + 3]), ms(truth[:, CENTER_INDEX:CENTER_INDEX + 3]))
    assert point_metrics(pred, truth) == pytest.approx(errors(ms(pred).reshape(-1, 3), ms(truth).reshape(-1, 3)))
    assert [FULL_CUBE_COLUMNS[i] for i in INNER_IN_FULL] == list(SMALL_CUBE_COLUMNS)


def test_lr_schedule():
    class A:
        lr, min_lr, epochs, warmup_epochs, scheduler = 1e-3, 1e-6, 10, 2, "cosine"
    assert lr_factor(1, A) == pytest.approx(0.5) and lr_factor(3, A) == pytest.approx(1.0)
    assert lr_factor(9, A) * A.lr > A.min_lr and lr_factor(10, A) * A.lr == pytest.approx(A.min_lr)
    A.scheduler, A.warmup_epochs = "none", 0
    assert lr_factor(5, A) == 1.0


def test_model_shapes_and_latent_bounds():
    m = SmallCubeAttentionSE(latent_dim=8).eval()
    recon, z = m(torch.randn(5, 81))
    assert recon.shape == (5, 81) and z.shape == (5, 8) and z.abs().max() <= 1
