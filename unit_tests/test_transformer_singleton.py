"""Tests for the singleton (centre-only) input size: transformer_singleton/.

The singleton reuses transformer_smaller_cube/train.py and rollout.py unchanged; these
tests cover what is new (the identity decoder and the field builder) and the
properties the shared code must then show on a singleton field: latent persistence
identical to true persistence, a zero reconstruction ceiling, and a normal
train / resume cycle.
"""
import json
import os

import h5py
import numpy as np
import pytest
import torch

from transformer_singleton.build_field import main as build_main
from transformer_singleton.identity_decoder import IdentityDecoder, check_identity, write_scripted
from transformer_smaller_cube.common import (INPUT_SIZES, NUM_TIME, NUM_X, NUM_Y, NUM_Z, X_COORDS, Y_COORDS, Z_COORDS,
                                             LatentField, input_size)
from transformer_smaller_cube.index_v1_windows import main as index_main
from transformer_smaller_cube.train import main as train_main

T = 85
CASES = ("3p6", "7p8")


def small_field(root, seed=0):
    """A minimal small-cube field (10 latents) with random truth; returns its directory."""
    rng = np.random.default_rng(seed)
    for c in CASES:
        d = root / c
        d.mkdir(parents=True)
        np.save(d / "latents.npy", rng.random((T, NUM_Y, NUM_Z, NUM_X, 10), dtype=np.float32))
        np.save(d / "centre.npy", rng.random((T, NUM_Y, NUM_Z, NUM_X, 3), dtype=np.float32))
        np.save(d / "v1_latent1.npy", rng.random((T, NUM_Y, NUM_Z, NUM_X), dtype=np.float32))
        np.save(d / "present.npy", np.ones((T, NUM_Y, NUM_Z), bool))
    (root / "manifest.json").write_text(json.dumps({"cases": list(CASES), "latent_dim": 10, "encoder": "unused",
                                                    "encoder_sha256": "test", "frames": {c: T for c in CASES},
                                                    "latent_source": "encode", "missing_lines": 0}))
    return root


def v1_window(field_dir, case, yi, zi, start):
    """A v1-format window whose latent_1 matches the field, so index_v1_windows can locate it."""
    l1 = np.load(field_dir / case / "v1_latent1.npy")
    w = np.zeros((NUM_TIME, NUM_X, 52), np.float32)
    w[:, :, 0] = l1[start - 1:start - 1 + NUM_TIME, yi, zi]
    w[:, :, 47] = X_COORDS
    w[:, :, 48], w[:, :, 49] = Y_COORDS[yi], Z_COORDS[zi]
    w[:, :, 50] = np.arange(NUM_TIME)[:, None]
    w[:, :, 51] = float(case.replace("p", "."))
    return w


def build(tmp_path, *extra):
    src = small_field(tmp_path / "small")
    dec = write_scripted(tmp_path / "identity.pt")
    out = tmp_path / "singleton"
    build_main(["--source-field", str(src), "--decoder", str(dec), "--output-dir", str(out), "--no-progress", *extra])
    return src, dec, out


def test_identity_decoder_round_trip(tmp_path):
    path = write_scripted(tmp_path / "id.pt")
    assert check_identity(path) == 0.0
    dec = torch.jit.load(str(path)).eval()
    x = torch.randn(7, 3)
    assert int(dec.latent_dim) == 3 and int(dec.centre_index) == 0
    assert torch.equal(dec.decode(x), x) and torch.equal(dec.encode(x), x) and torch.equal(dec(x), x)


def test_check_identity_rejects_other_decoders(tmp_path):
    class Doubler(IdentityDecoder):
        @torch.jit.export
        def decode(self, z: torch.Tensor) -> torch.Tensor:
            return 2 * z

    torch.jit.script(Doubler().eval()).save(str(tmp_path / "double.pt"))
    with pytest.raises(ValueError, match="not an identity"):
        check_identity(tmp_path / "double.pt")
    torch.jit.script(IdentityDecoder(latent_dim=10).eval()).save(str(tmp_path / "wide.pt"))
    with pytest.raises(ValueError, match="latent_dim"):
        check_identity(tmp_path / "wide.pt")


def test_input_size_labels():
    assert input_size({"latent_source": "stored"}) == "large"
    assert input_size({"latent_source": "encode"}) == "small" and input_size({}) == "small"
    assert input_size({"input_size": "singleton", "latent_source": "centre"}) == "singleton"
    assert set(INPUT_SIZES) == {"large", "small", "singleton"}
    with pytest.raises(ValueError):
        input_size({"input_size": "huge"})


def test_build_field_layout_and_manifest(tmp_path):
    src, dec, out = build(tmp_path)
    m = json.loads((out / "manifest.json").read_text())
    assert m["latent_dim"] == 3 and m["input_size"] == "singleton" and m["latent_source"] == "centre"
    assert m["centre_index"] == 0 and m["decoder_check_max_abs"] == 0.0 and m["source_latent_dim"] == 10
    assert m["link_mode"] == "hardlink" and m["cases"] == list(CASES) and m["frames"] == {c: T for c in CASES}
    for c in CASES:
        centre = np.load(src / c / "centre.npy")
        np.testing.assert_array_equal(np.load(out / c / "latents.npy"), centre)       # input = the velocity itself
        np.testing.assert_array_equal(np.load(out / c / "centre.npy"), centre)        # truth unchanged
        assert os.stat(out / c / "latents.npy").st_ino == os.stat(src / c / "centre.npy").st_ino
        for name in ("v1_latent1.npy", "present.npy"):
            np.testing.assert_array_equal(np.load(out / c / name), np.load(src / c / name))
    tokens, truth = LatentField(out).window("7p8", 4, 2, 3)
    assert tokens.shape == (NUM_TIME, NUM_X, 8)                                       # 3 velocity + 5 meta
    np.testing.assert_array_equal(tokens[..., :3], truth)
    with pytest.raises(FileExistsError):
        build_main(["--source-field", str(src), "--decoder", str(dec), "--output-dir", str(out), "--no-progress"])


def test_build_field_verifies_truth_against_other_fields(tmp_path):
    other = small_field(tmp_path / "other")                       # same seed: identical truth, different directory
    _, _, out = build(tmp_path, "--verify-field", str(other))
    assert json.loads((out / "manifest.json").read_text())["truth_verified_against"] == [str(other.resolve())]

    bad = small_field(tmp_path / "bad")
    c = np.load(bad / "7p8" / "centre.npy")
    c[3, 1, 1, 1, 0] += 1e-3
    np.save(bad / "7p8" / "centre.npy", c)
    with pytest.raises(ValueError, match="7p8"):
        build_main(["--source-field", str(tmp_path / "small"), "--decoder", str(tmp_path / "identity.pt"),
                    "--verify-field", str(bad), "--output-dir", str(tmp_path / "s2"), "--no-progress"])


def test_train_on_singleton_field_persistence_equals_latent_persistence(tmp_path):
    _, _, field = build(tmp_path)
    specs = [("3p6", 2, 3, 1), ("7p8", 10, 5, 6)]
    for name in ("train", "val"):
        with h5py.File(tmp_path / f"{name}.h5", "w") as f:
            f["data"] = np.stack([v1_window(field, *s) for s in specs])
        index_main(["--v1-h5", str(tmp_path / f"{name}.h5"), "--field-dir", str(field),
                    "--output", str(tmp_path / f"{name}_idx"), "--workers", "1", "--no-progress"])
    out = tmp_path / "run"
    base = ["--field-dir", str(field), "--train-index", str(tmp_path / "train_idx.npz"),
            "--val-index", str(tmp_path / "val_idx.npz"), "--output-dir", str(out), "--batch-size", "1",
            "--accum-steps", "2", "--val-windows", "2", "--device", "cpu", "--no-progress",
            "--predict-delta", "--normalize", "--reference-windows", "2"]
    train_main(base + ["--epochs", "1"])
    s = json.loads((out / "summary.json").read_text())
    assert s["model_config"]["LATENT_DIM"] == 3 and s["model_config"]["INPUT_DIM"] == 8
    for scope in ("all_frames", "final_frame"):
        v = s["latest_validation_m_per_s"][scope]
        assert v["latent_persistence"] == v["persistence"]                          # no codec: identical
        assert v["reconstruction"]["global_centroid_l2"] == 0.0                     # no ceiling
    train_main(base + ["--epochs", "2", "--resume", str(out / "last.pt")])
    assert json.loads((out / "summary.json").read_text())["epochs_completed"] == 2
