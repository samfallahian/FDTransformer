import json

import numpy as np
import pandas as pd
import pytest
import torch

from encoder_smaller_cube.build_dataset import main as build_main, plan_files
from encoder_smaller_cube.cube_columns import CENTER_INDEX, INPUT_DIM, SMALL_CUBE_COLUMNS
from encoder_smaller_cube.models import SmallCubeAttentionSE
from encoder_smaller_cube.train import main as train_main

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
    scripted = torch.jit.load(str(run / "best_scripted.pt"))
    x = torch.from_numpy(va["cubes"][:4])
    assert scripted.encode(x).shape == (4, 10)
    assert scripted.decode(scripted.encode(x)).shape == (4, 81)
    with pytest.raises(FileExistsError):
        train_main(["--data-dir", str(data), "--output-dir", str(run), "--epochs", "1"])


def test_model_shapes_and_latent_bounds():
    m = SmallCubeAttentionSE(latent_dim=8).eval()
    recon, z = m(torch.randn(5, 81))
    assert recon.shape == (5, 81) and z.shape == (5, 8) and z.abs().max() <= 1
