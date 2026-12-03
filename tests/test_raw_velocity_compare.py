"""Raw-velocity comparison: exact source recovery, contract checks, scoring."""

import json
import os
import subprocess
import sys
import types

import h5py
import numpy as np
import pytest
import torch

pd = pytest.importorskip("pandas", reason="install the data-prep extra")

_HERE = os.path.dirname(os.path.abspath(__file__))
_MOD_DIR = os.path.dirname(_HERE)
if _MOD_DIR not in sys.path:
    sys.path.insert(0, _MOD_DIR)

import compare_raw_velocity as R                    # noqa: E402
import model_variants as MV                         # noqa: E402
import train_production_transformer_deep_dive as T  # noqa: E402
from ae_contract import VELOCITY_MIN_MPS, VELOCITY_RANGE_MPS  # noqa: E402

X = [-18, -14, -10, -6, -2, 1, 5, 9, 13, 17]
CUBE = [f"velocity_dx_{a}_dy_{b}_dz_{c}_{k}" for a in range(-2, 3)
        for b in range(-2, 3) for c in range(-2, 3) for k in "xyz"]


def frame_df(step, points, rng):
    """One upstream wLatent pickle: points = {(x, y, z): latent(47)}."""
    rows = []
    for (x, y, z), lat in points.items():
        orig = rng.uniform(-0.15, 0.2, 3)
        scaled = ((orig - VELOCITY_MIN_MPS) / VELOCITY_RANGE_MPS).astype(np.float32)
        cube = rng.uniform(0, 1, 375).astype(np.float32)
        cube[186:189] = scaled
        row = {"x": x, "y": y, "z": z, "time": step,
               "vx": scaled[0], "vy": scaled[1], "vz": scaled[2],
               "original_vx": orig[0], "original_vy": orig[1], "original_vz": orig[2]}
        row.update(dict(zip(CUBE, cube)))
        row.update({f"latent_{i + 1}": np.float32(v) for i, v in enumerate(lat)})
        rows.append(row)
    return pd.DataFrame(rows)


def write_tree(root, code, total, yz, latent_fn, drop=(), seed=0):
    """Write steps 1..total; `latent_fn(step, y, z, x)` gives each latent."""
    rng = np.random.default_rng(seed)
    (root / code).mkdir(parents=True, exist_ok=True)
    for step in range(1, total + 1):
        pts = {}
        for y, z in yz:
            for x in X + [0]:                       # x=0 is not a station
                if (step, y, z, x) not in drop:
                    pts[(x, y, z)] = latent_fn(step, y, z, x)
        frame_df(step, pts, rng).to_pickle(
            root / code / f"{step:04d}.pkl.gz", compression="gzip")


def builder():
    os.environ.setdefault("PFD_DATA_DIR", os.path.join(_HERE, "__pycache__"))
    from data_prep import prepare_data as P
    return P


def builder_window(root, code, y, z, start, n):
    """The exact `process_set()` assembly for one plan."""
    P = builder()
    seq = np.zeros((n, 10, 52), np.float32)
    for t in range(n):
        path = root / code / f"{start + t:04d}.pkl.gz"
        data = P.extract_from_file((str(path), [(y, z)], P.parse_param(code)))[(y, z)]
        data = data.copy()
        data[:, 50] = float(t)
        seq[t] = data
    return seq


def smooth_latent(step, y, z, x):
    rng = np.random.default_rng(abs(hash((step, y, z, x))) % 2**32)
    return (0.3 * rng.standard_normal(47)).astype(np.float32)


def test_source_frame_matches_builder_and_reads_physical_truth(tmp_path):
    write_tree(tmp_path, "6p4", 2, [(2, 3)], smooth_latent, drop={(2, 2, 3, 17)})
    path = tmp_path / "6p4" / "0002.pkl.gz"
    frame = R.read_source_frame(str(path), 2, {(2, 3)})[(2, 3)]
    expected = builder().extract_from_file((str(path), [(2, 3)], 10.0))[(2, 3)]
    assert frame.latent.dtype == np.float32
    np.testing.assert_array_equal(frame.latent, expected[:, :47])
    df = pd.read_pickle(path, compression="gzip").set_index("x")
    truth = df.loc[X[:-1], ["original_vx", "original_vy", "original_vz"]].to_numpy()
    np.testing.assert_allclose(frame.velocity_mps[:-1], truth, rtol=0, atol=1e-7)
    assert frame.present.tolist() == [True] * 9 + [False]
    assert np.isnan(frame.velocity_mps[-1]).all()


@pytest.mark.parametrize("defect", ["units", "cube_center", "time", "duplicate"])
def test_source_frame_rejects_contract_violations(tmp_path, defect):
    write_tree(tmp_path, "6p4", 1, [(2, 3)], smooth_latent)
    path = tmp_path / "6p4" / "0001.pkl.gz"
    df = pd.read_pickle(path, compression="gzip")
    if defect == "units":
        df.loc[0, "original_vx"] += 1e-3
    elif defect == "cube_center":
        df.loc[0, CUBE[186]] += 0.25
    elif defect == "time":
        df["time"] = 7
    else:
        df = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    df.to_pickle(path, compression="gzip")
    with pytest.raises(R.SourceContractError, match=defect):
        R.read_source_frame(str(path), 1, {(2, 3)})


def test_recover_windows_requires_unique_exact_source_match(tmp_path):
    yz = [(2, 3), (4, 5), (6, 7)]

    def latent(step, y, z, x):
        if (y, z) == (6, 7):                       # time-invariant -> ambiguous
            return smooth_latent(1, y, z, x)
        return smooth_latent(step, y, z, x)

    write_tree(tmp_path, "6p4", 12, yz, latent, drop={(10, 4, 5, x) for x in X})
    rows = np.stack([
        builder_window(tmp_path, "6p4", 2, 3, 5, 4),      # exact, start 5
        builder_window(tmp_path, "6p4", 2, 3, 6, 4),      # off the window grid
        builder_window(tmp_path, "6p4", 6, 7, 1, 4),      # identical windows
        builder_window(tmp_path, "6p4", 4, 5, 1, 4),      # exact, start 1
    ])
    shifted_t = rows[3].copy()
    shifted_t[:, :, 50] += 1
    rows = np.concatenate([rows, shifted_t[None]])
    found, frames = R.recover_windows(rows, str(tmp_path), total_timestamps=12)
    assert [r["status"] for r in found] == [
        "recovered", "rejected", "rejected", "recovered", "rejected"]
    assert found[0]["start_step"] == 5 and found[3]["start_step"] == 1
    assert found[1]["reason"] == "no_exact_source_window"
    assert found[2]["reason"] == "ambiguous_source_windows:[1, 5, 9]"
    assert found[4]["reason"].startswith("h5_metadata_inconsistent")
    assert found[0]["source_files"][0].endswith("6p4/0005.pkl.gz")
    raw, present = R.assemble_raw(found, frames, n_frames=4)
    assert present[0].all() and not present[1].any()
    expected = frames[("6p4", 6)][(2, 3)].velocity_mps
    np.testing.assert_array_equal(raw[0, 1], expected)


def test_scores_physical_errors_and_exact_decomposition():
    # one row, two future frames, two stations, three components
    raw = np.zeros((1, 2, 2, 3))
    tgt = np.full((1, 2, 2, 3), 0.1)                 # AE error a = +0.1
    pred = tgt.copy()
    pred[0, 0] += 0.2                                # forecast error f, frame 1
    pred[0, 1] -= 0.1                                # f = -0.1 cancels a
    pers_dec = np.full((1, 2, 2, 3), 0.4)
    raw_last = np.full((1, 2, 3), 0.3)
    present = np.ones((1, 2, 2), bool)
    present[0, 1, 1] = False                         # missing raw token
    out = R.score(pred, tgt, pers_dec, raw, raw_last, present, ["11p4"])

    overall = out["overall"]
    assert overall["scored_tokens"] == 3 and overall["masked_tokens"] == 1
    # frame 1: model-raw error 0.3 (2 tokens), frame 2: 0.0 (1 token)
    assert overall["model_vs_raw"]["mse"] == pytest.approx(2 * 0.09 / 3)
    assert overall["model_vs_raw"]["mae"] == pytest.approx(0.2)
    assert overall["ae_reconstruction_vs_raw"]["rmse"] == pytest.approx(0.1)
    assert overall["persistence_raw_vs_raw"]["mse"] == pytest.approx(0.09)
    assert overall["persistence_decoded_vs_raw"]["mse"] == pytest.approx(0.16)
    assert overall["model_vs_decoded_target"]["mse"] == pytest.approx(
        (2 * 0.04 + 0.01) / 3)
    d = overall["decomposition"]
    assert d["cross_term"] == pytest.approx(2 * (2 * 0.02 - 0.01) / 3)
    assert d["identity_residual"] == pytest.approx(0, abs=1e-15)
    assert out["per_frame"]["model_vs_raw_mse"] == pytest.approx([0.09, 0.0])
    assert out["per_frame"]["scored_tokens"] == [2, 1]
    assert out["per_experiment"]["11p4"]["model_vs_raw"]["mse"] == pytest.approx(
        overall["model_vs_raw"]["mse"])
    assert out["frame_1"]["model_vs_raw"]["mse"] == pytest.approx(0.09)


@pytest.mark.skipif(not os.path.exists(T.Config.DECODER_SCRIPTED_PATH),
                    reason="frozen decoder asset unavailable")
def test_cli_matches_decoded_audit_and_is_read_only(tmp_path):
    cfg = dict(T.config_dict())
    cfg.update(EMBED_SIZE=32, N_LAYERS=1, N_HEADS=2, DROPOUT=0.0,
               NUM_TIME=14, SEQ_LEN=140, USE_META_COLS=False)
    cfg = types.SimpleNamespace(**cfg)
    torch.manual_seed(0)
    model = MV.get_model(cfg)
    model.set_feature_stats(torch.zeros(model.feat_mean.numel()),
                            torch.full((model.feat_std.numel(),), 0.05))
    ckpt = tmp_path / "ckpt" / "model.pt"
    ckpt.parent.mkdir()
    torch.save({"config": vars(cfg), "model_state_dict": model.state_dict(),
                "weights_source": "ema", "step": 3}, ckpt)

    src = tmp_path / "src"
    plans = [("3p6", 2, 3, 15), ("6p4", 4, 5, 1), ("11p4", 6, 7, 15)]
    for code, y, z, _ in plans:
        write_tree(src, code, 28, [(y, z)], smooth_latent, seed=len(code))
    rows = np.stack([builder_window(src, c, y, z, s, 14) for c, y, z, s in plans])
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    with h5py.File(data_dir / "val_80.h5", "w") as f:
        f.create_dataset("data", data=rows)
        f.attrs.update(split_version="synthetic", source_root=str(src),
                       total_timestamps=28, num_time=14)
    snapshot = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}

    common = ["--checkpoint", str(ckpt), "--data-dir", str(data_dir),
              "--device", "cpu", "--rollout-seqs", "3", "--batch-size", "2"]
    audit = subprocess.run([sys.executable, os.path.join(_MOD_DIR, "evaluate_checkpoint.py"),
                            *common], capture_output=True, text=True)
    assert audit.returncode == 0, audit.stderr
    audit = json.loads(audit.stdout[audit.stdout.index("{"):])
    out = tmp_path / "report.json"
    cmd = [sys.executable, os.path.join(_MOD_DIR, "compare_raw_velocity.py"),
           *common, "--workers", "0", "--output", str(out)]
    run = subprocess.run(cmd, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    report = json.loads(out.read_text())
    assert report["cohort"] == "r500_audit_rows_exact_source_recovery"
    assert report["source_root"] == str(src)
    assert report["recovery"]["recovered"] == 3 and report["recovery"]["rejected"] == 0
    assert [r["start_step"] for r in report["rows"]] == [15, 1, 15]
    o = report["scores"]["overall"]
    assert o["model_vs_decoded_target"]["mse"] == pytest.approx(
        audit["metrics"]["rollout_mse"], rel=1e-5)
    assert o["decomposition"]["identity_residual"] == pytest.approx(0, abs=1e-12)
    assert o["ae_reconstruction_vs_raw"]["mse"] > 0
    assert set(report["scores"]["per_experiment"]) == {"3p6", "6p4", "11p4"}
    assert {p: p.read_bytes() for p in tmp_path.rglob("*")
            if p.is_file() and p != out} == snapshot

    before = out.read_bytes()
    again = subprocess.run(cmd, capture_output=True, text=True)
    assert again.returncode != 0 and "exists" in again.stderr
    assert out.read_bytes() == before
