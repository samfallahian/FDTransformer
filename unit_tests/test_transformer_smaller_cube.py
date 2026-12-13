import json

import h5py
import numpy as np
import pandas as pd
import pytest
import torch

from encoder_smaller_cube.cube_columns import FULL_CUBE_COLUMNS
from encoder_smaller_cube.models import SmallCubeAttentionSE
from transformer_smaller_cube.build_latent_field import main as build_main
from transformer_smaller_cube.common import (NUM_TIME, NUM_X, NUM_Y, NUM_Z, SEQ_LEN, X_COORDS, Y_COORDS, Z_COORDS,
                                             LatentField, case_name)
from transformer_smaller_cube.index_v1_windows import main as index_main
from transformer_smaller_cube.train import (ModelConfig, OrderedTransformerV1, fit_reference, linear_features, linear_predict,
                                            make_norm, predict, zero_head)
from transformer_smaller_cube.train import main as train_main

T = 85
CASES = ("3p6", "7p8")


def scripted_encoder(path, latent=10):
    torch.manual_seed(0)
    torch.jit.script(SmallCubeAttentionSE(latent_dim=latent).eval()).save(str(path))


def synthetic_field(root, encoder):
    rng = np.random.default_rng(0)
    for c in CASES:
        d = root / c
        d.mkdir(parents=True)
        np.save(d / "latents.npy", rng.random((T, NUM_Y, NUM_Z, NUM_X, 10), dtype=np.float32))
        np.save(d / "centre.npy", rng.random((T, NUM_Y, NUM_Z, NUM_X, 3), dtype=np.float32))
        np.save(d / "v1_latent1.npy", rng.random((T, NUM_Y, NUM_Z, NUM_X), dtype=np.float32))
        present = np.ones((T, NUM_Y, NUM_Z), bool)
        present[50, 0, 0] = False
        np.save(d / "present.npy", present)
    (root / "manifest.json").write_text(json.dumps({"cases": list(CASES), "latent_dim": 10, "encoder": str(encoder),
                                                    "encoder_sha256": "test", "frames": {c: T for c in CASES}}))


def v1_window(field_dir, case, yi, zi, start):
    l1 = np.load(field_dir / case / "v1_latent1.npy")
    w = np.zeros((NUM_TIME, NUM_X, 52), np.float32)
    w[:, :, 0] = l1[start - 1:start - 1 + NUM_TIME, yi, zi]
    w[:, :, 47] = X_COORDS
    w[:, :, 48], w[:, :, 49] = Y_COORDS[yi], Z_COORDS[zi]
    w[:, :, 50] = np.arange(NUM_TIME)[:, None]
    w[:, :, 51] = float(case.replace("p", "."))
    return w


def test_case_names_round_trip():
    assert [case_name(v) for v in (3.6, 7.8, 10.4, 11.4)] == ["3p6", "7p8", "10p4", "11p4"]


def test_build_latent_field_from_frames(tmp_path):
    src, enc, out = tmp_path / "src", tmp_path / "enc.pt", tmp_path / "field"
    scripted_encoder(enc)
    grid = pd.MultiIndex.from_product([X_COORDS, Y_COORDS, Z_COORDS], names=["x", "y", "z"]).to_frame(index=False)
    rng = np.random.default_rng(1)
    for t in (1, 2):
        df = grid.copy()
        cube = pd.DataFrame(rng.random((len(df), 375), dtype=np.float32), columns=FULL_CUBE_COLUMNS)
        df = pd.concat([df, cube], axis=1)
        df["latent_1"] = rng.random(len(df), dtype=np.float32)
        df = df.drop(index=[5])  # one missing x-position on one line in frame 1 only
        if t == 2:
            df = pd.concat([df, grid.iloc[[5]].join(cube.iloc[[5]]).assign(latent_1=0.5)])
        (src / "3p6").mkdir(parents=True, exist_ok=True)
        df.to_pickle(src / "3p6" / f"{t:04d}.pkl.gz", compression="gzip")
    build_main(["--source-root", str(src), "--encoder", str(enc), "--output-dir", str(out), "--workers", "1", "--no-progress"])
    m = json.loads((out / "manifest.json").read_text())
    assert m["cases"] == ["3p6"] and m["latent_dim"] == 10 and m["missing_lines"] == 1
    present = np.load(out / "3p6" / "present.npy")
    assert present.shape == (2, NUM_Y, NUM_Z) and not present[0].all() and present[1].all()
    # Latents equal the encoder applied to the row's 81 inner values
    df = pd.read_pickle(src / "3p6" / "0002.pkl.gz", compression="gzip")
    row = df[(df.x == X_COORDS[3]) & (df.y == Y_COORDS[4]) & (df.z == Z_COORDS[2])]
    from encoder_smaller_cube.cube_columns import SMALL_CUBE_COLUMNS
    enc_m = torch.jit.load(str(enc))
    expected = enc_m.encode(torch.from_numpy(row[list(SMALL_CUBE_COLUMNS)].to_numpy(np.float32))).detach().numpy()[0]
    np.testing.assert_allclose(np.load(out / "3p6" / "latents.npy")[1, 4, 2, 3], expected, rtol=1e-5, atol=1e-6)
    with pytest.raises(FileExistsError):
        build_main(["--source-root", str(src), "--encoder", str(enc), "--output-dir", str(out), "--workers", "1"])


class FakeV1Decoder(torch.nn.Module):
    latent_dim: int

    def __init__(self):
        super().__init__()
        self.latent_dim = 47
        self.lin = torch.nn.Linear(47, 375)

    @torch.jit.export
    def decode(self, z):
        return self.lin(z)

    def forward(self, z):
        return self.decode(z)


def test_build_latent_field_from_stored_v1_latents(tmp_path):
    src, dec, out = tmp_path / "src", tmp_path / "v1.pt", tmp_path / "field"
    torch.manual_seed(0)
    torch.jit.script(FakeV1Decoder().eval()).save(str(dec))
    grid = pd.MultiIndex.from_product([X_COORDS, Y_COORDS, Z_COORDS], names=["x", "y", "z"]).to_frame(index=False)
    rng = np.random.default_rng(2)
    for t in (1, 2):
        df = pd.concat([grid, pd.DataFrame(rng.random((len(grid), 375), dtype=np.float32), columns=FULL_CUBE_COLUMNS)], axis=1)
        lat = pd.DataFrame(rng.random((len(grid), 47), dtype=np.float32), columns=[f"latent_{i}" for i in range(1, 48)])
        df = pd.concat([df, lat], axis=1)
        (src / "7p8").mkdir(parents=True, exist_ok=True)
        df.to_pickle(src / "7p8" / f"{t:04d}.pkl.gz", compression="gzip")
    build_main(["--source-root", str(src), "--encoder", str(dec), "--output-dir", str(out), "--latent-source", "stored",
                "--workers", "1", "--no-progress"])
    m = json.loads((out / "manifest.json").read_text())
    assert m["latent_dim"] == 47 and m["latent_source"] == "stored" and m["centre_index"] == 186
    assert m["missing_lines"] == 0 and m["decoder_check_centre_l2_m_per_s"] > 0
    df = pd.read_pickle(src / "7p8" / "0002.pkl.gz", compression="gzip")
    row = df[(df.x == X_COORDS[3]) & (df.y == Y_COORDS[4]) & (df.z == Z_COORDS[2])]
    np.testing.assert_array_equal(np.load(out / "7p8" / "latents.npy")[1, 4, 2, 3],
                                  row[[f"latent_{i}" for i in range(1, 48)]].to_numpy(np.float32)[0])
    np.testing.assert_array_equal(np.load(out / "7p8" / "v1_latent1.npy")[1, 4, 2, 3], row["latent_1"].to_numpy(np.float32)[0])
    enc = tmp_path / "enc10.pt"
    scripted_encoder(enc)
    with pytest.raises(ValueError):
        build_main(["--source-root", str(src), "--encoder", str(enc), "--output-dir", str(tmp_path / "bad"),
                    "--latent-source", "stored", "--workers", "1", "--no-progress"])


def test_index_train_resume(tmp_path):
    field, enc = tmp_path / "field", tmp_path / "enc.pt"
    scripted_encoder(enc)
    synthetic_field(field, enc)
    specs = [("3p6", 2, 3, 1), ("7p8", 10, 5, 6), ("3p6", 0, 0, 1)]       # last one covers a missing line
    for name, rows in (("train", specs), ("val", specs[:2])):
        with h5py.File(tmp_path / f"{name}.h5", "w") as f:
            data = np.stack([v1_window(field, *s) for s in rows])
            if name == "train":
                data = np.concatenate([data, data[:1]])
                data[-1, 40, :, 0] += 1                                     # corrupt one frame
            f["data"] = data
        index_main(["--v1-h5", str(tmp_path / f"{name}.h5"), "--field-dir", str(field),
                    "--output", str(tmp_path / f"{name}_idx"), "--workers", "1", "--no-progress"])
    rep = json.loads((tmp_path / "train_idx.json").read_text())
    assert rep["verified"] == 2 and rep["status"] == {"ok": 2, "missing_rows": 1, "frames_mismatch": 1}
    idx = np.load(tmp_path / "train_idx.npz")
    assert [str(idx["cases"][c]) for c in idx["case"]] == ["3p6", "7p8"]
    assert idx["start"].tolist() == [1, 6] and idx["yi"].tolist() == [2, 10]

    tokens, centre = LatentField(field).window("7p8", 10, 5, 6)
    assert tokens.shape == (NUM_TIME, NUM_X, 15) and centre.shape == (NUM_TIME, NUM_X, 3)
    np.testing.assert_array_equal(tokens[..., :10], np.load(field / "7p8" / "latents.npy")[5:85, 10, 5])
    assert tokens[3, 7, 13] == 3 and tokens[0, 0, 14] == pytest.approx(7.8)

    out = tmp_path / "run"
    base = ["--field-dir", str(field), "--train-index", str(tmp_path / "train_idx.npz"), "--val-index", str(tmp_path / "val_idx.npz"),
            "--output-dir", str(out), "--batch-size", "1", "--accum-steps", "2", "--val-windows", "2", "--device", "cpu", "--no-progress"]
    train_main(base + ["--epochs", "1"])
    s = json.loads((out / "summary.json").read_text())
    assert s["epochs_completed"] == 1 and s["steps"] == 1 and s["start"] is None
    for scope in ("all_frames", "final_frame"):
        for name in ("transformer", "persistence", "latent_persistence", "reconstruction"):
            assert set(s["latest_validation_m_per_s"][scope][name]) == {"global_centroid_l2", "mean_centroid_l2", "component_rmse", "component_mae"}
    with pytest.raises(FileExistsError):
        train_main(base + ["--epochs", "1"])
    train_main(base + ["--epochs", "2", "--resume", str(out / "last.pt")])
    s = json.loads((out / "summary.json").read_text())
    assert s["epochs_completed"] == 2 and s["start"]["mode"] == "resume" and len(open(out / "history.csv").readlines()) == 3
    warm = tmp_path / "warm"
    train_main([*base[:7], str(warm), *base[8:], "--epochs", "1", "--init-from", str(out / "best.pt")])
    assert json.loads((warm / "summary.json").read_text())["start"]["mode"] == "warm_start"

    # --predict-delta: warm start from the absolute run zeroes the head; objective mismatches are refused
    delta = tmp_path / "delta"
    dbase = [*base[:7], str(delta), *base[8:]]
    train_main(dbase + ["--epochs", "1", "--predict-delta", "--init-from", str(out / "best.pt")])
    s = json.loads((delta / "summary.json").read_text())
    assert s["objective"] == "delta"
    assert "final_latent_persistence_global_centroid_l2" in open(delta / "history.csv").readline() and s["start"]["output_head_zeroed"] and s["start"]["source_objective"] == "absolute"
    with pytest.raises(ValueError):
        train_main(dbase + ["--epochs", "2", "--resume", str(delta / "last.pt")])          # missing --predict-delta
    train_main(dbase + ["--epochs", "2", "--predict-delta", "--resume", str(delta / "last.pt")])
    assert json.loads((delta / "summary.json").read_text())["epochs_completed"] == 2
    with pytest.raises(ValueError):
        train_main([*base[:7], str(tmp_path / "bad"), *base[8:], "--epochs", "1", "--init-from", str(delta / "best.pt")])

    # --normalize: from scratch, linear baseline logged, normalize mismatches refused
    nrm = tmp_path / "norm"
    nbase = [*base[:7], str(nrm), *base[8:], "--predict-delta", "--normalize", "--reference-windows", "2"]
    train_main(nbase + ["--epochs", "1"])
    s = json.loads((nrm / "summary.json").read_text())
    assert s["scaling"] == "normalized" and s["reference"]["windows"] == 2 and len(s["reference"]["token_std"]) == 15
    assert set(s["latest_validation_m_per_s"]["final_frame"]) == {"transformer", "persistence", "latent_persistence", "linear", "reconstruction"}
    assert "final_linear_global_centroid_l2" in open(nrm / "history.csv").readline()
    with pytest.raises(ValueError):
        train_main([a for a in nbase if a != "--normalize"] + ["--epochs", "2", "--resume", str(nrm / "last.pt")])
    train_main(nbase + ["--epochs", "2", "--resume", str(nrm / "last.pt")])
    assert json.loads((nrm / "summary.json").read_text())["epochs_completed"] == 2
    with pytest.raises(ValueError):
        train_main([*base[:7], str(tmp_path / "bad2"), *base[8:], "--epochs", "1", "--predict-delta",
                    "--init-from", str(nrm / "best.pt")])                   # normalized weights into a raw run


def test_delta_zero_head_is_persistence():
    torch.manual_seed(0)
    model = OrderedTransformerV1(ModelConfig(10)).eval()
    zero_head(model)
    tokens = torch.randn(2, SEQ_LEN, 15)
    with torch.no_grad():
        pred = predict(model, tokens, 10, delta=True)
    assert pred.shape == (2, SEQ_LEN - 1, 10)
    # prediction j targets token j+1; from frame 1 on it must equal the same-x token one frame earlier
    torch.testing.assert_close(pred[:, NUM_X - 1:], tokens[:, :SEQ_LEN - NUM_X, :10], rtol=0, atol=0)
    torch.testing.assert_close(pred[:, :NUM_X - 1], tokens[:, :NUM_X - 1, :10], rtol=0, atol=0)


def test_zero_delta_ties_latent_persistence(tmp_path):
    from torch.utils.data import DataLoader
    from transformer_smaller_cube.train import WindowDataset, validate
    field, enc = tmp_path / "field", tmp_path / "enc.pt"
    scripted_encoder(enc)
    synthetic_field(field, enc)
    with h5py.File(tmp_path / "v.h5", "w") as f:
        f["data"] = np.stack([v1_window(field, *s) for s in [("3p6", 2, 3, 1), ("7p8", 10, 5, 6)]])
    index_main(["--v1-h5", str(tmp_path / "v.h5"), "--field-dir", str(field), "--output", str(tmp_path / "v_idx"),
                "--workers", "1", "--no-progress"])
    model = OrderedTransformerV1(ModelConfig(10)).eval()
    zero_head(model)
    _, met = validate(model, torch.jit.load(str(enc)).eval(), DataLoader(WindowDataset(field, tmp_path / "v_idx.npz"), batch_size=2),
                      10, torch.device("cpu"), False, delta=True)
    for scope in ("all_frames", "final_frame"):
        assert met[scope]["transformer"] == pytest.approx(met[scope]["latent_persistence"], rel=1e-6)
        assert met[scope]["latent_persistence"] != pytest.approx(met[scope]["persistence"], rel=1e-6)


def test_linear_features_alignment():
    torch.manual_seed(1)
    z = torch.randn(2, NUM_TIME, NUM_X, 10, dtype=torch.float64)
    f = linear_features(z, k=3)                                          # (2, 79, 26, 41); index f predicts frame f+1
    assert f.shape == (2, NUM_TIME - 1, NUM_X, 41)
    t, x = 10, 7
    fi = t - 1
    torch.testing.assert_close(f[:, fi, x, 0:10], z[:, t - 1, x] - z[:, t - 2, x])
    torch.testing.assert_close(f[:, fi, x, 20:30], z[:, t - 3, x] - z[:, t - 4, x])
    torch.testing.assert_close(f[:, fi, x, 30:40], z[:, t, x - 1] - z[:, t - 1, x - 1])   # neighbour, current frame
    assert (f[:, fi, 0, 30:40] == 0).all() and (f[:, 0, x, 10:30] == 0).all() and (f[..., 40] == 1).all()


def test_fit_reference_recovers_linear_rule_and_norm_zero_is_persistence():
    torch.manual_seed(2)
    windows = []
    for _ in range(6):                                                   # z_t = z_{t-1} + 0.5 (z_{t-1} - z_{t-2}) + noise
        z = torch.zeros(NUM_TIME, NUM_X, 10)
        z[1] = 0.01 * torch.randn(NUM_X, 10)
        for t in range(2, NUM_TIME):
            z[t] = z[t - 1] + 0.5 * (z[t - 1] - z[t - 2]) + 0.01 * torch.randn(NUM_X, 10)
        meta = torch.randn(NUM_TIME, NUM_X, 5) * 30
        windows.append((torch.cat([z, meta], -1).reshape(SEQ_LEN, 15), torch.zeros(SEQ_LEN, 3)))
    ref = fit_reference(windows, 10, 3, progress=False)
    torch.testing.assert_close(ref["linear_weights"][:10], 0.5 * torch.eye(10), atol=0.05, rtol=0)
    assert ref["in_std"][10:].min() > 10 and ref["temporal_change_std"].shape == (10,)
    tokens = torch.stack([w[0] for w in windows[:2]])
    assert linear_predict(tokens, ref["linear_weights"], 10).shape == (2, SEQ_LEN - NUM_X, 10)
    model = OrderedTransformerV1(ModelConfig(10)).eval()
    zero_head(model)
    with torch.no_grad():
        pred = predict(model, tokens, 10, True, make_norm(ref, 10, True, torch.device("cpu")))
    torch.testing.assert_close(pred[:, NUM_X - 1:], tokens[:, :SEQ_LEN - NUM_X, :10], rtol=0, atol=0)
