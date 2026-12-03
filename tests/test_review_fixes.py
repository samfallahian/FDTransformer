"""Regression tests for the 2026-11-05 fixes (docs/CHANGES_2026-11-05.md).

All synthetic and CPU-only, a few seconds total. Tests that need the frozen
GEN3 decoder skip when `assets/Model_GEN3_05_..._scripted.pt` is absent.
"""
import copy
import os
import sys
import tempfile
import types

import pytest
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_MOD_DIR = os.path.dirname(_HERE)
if _MOD_DIR not in sys.path:
    sys.path.insert(0, _MOD_DIR)

import model_variants as MV                       # noqa: E402
import train_production_transformer_deep_dive as T  # noqa: E402

HAVE_DECODER = os.path.exists(
    os.environ.get("PFD_DECODER_PATH") or T.Config.DECODER_SCRIPTED_PATH)


def tiny_cfg(**over):
    """A SimpleNamespace copy of Config with a tiny model."""
    d = dict(T.config_dict())
    d.update(EMBED_SIZE=32, N_LAYERS=1, N_HEADS=2, DROPOUT=0.0)
    d.update(over)
    return types.SimpleNamespace(**d)


def with_stats(model, cfg, seed=0):
    g = torch.Generator().manual_seed(seed)
    width = model.feat_mean.numel()
    mean = torch.randn(width, generator=g) * 0.01
    std = torch.rand(width, generator=g) * 0.03 + 0.01
    model.set_feature_stats(mean, std)
    return model


def synth_tokens(cfg, B=3, params=(5.6, 10.0, 17.8), seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(B, cfg.SEQ_LEN, cfg.INPUT_DIM, generator=g) * 0.02
    t = torch.arange(cfg.NUM_TIME).repeat_interleave(cfg.NUM_X).float()
    x[..., cfg.LATENT_DIM + 3] = t
    for i in range(B):
        x[i, :, cfg.LATENT_DIM + 4] = params[i % len(params)]
    return x


# --------------------------------------------------------------- fix 1 ----
def test_latent_loss_reaches_every_latent_dim():
    pred = torch.zeros(2, 5, 47, requires_grad=True)
    tgt = torch.randn(2, 5, 47)
    std = torch.rand(47) + 0.5
    T.latent_consistency_loss(pred, tgt, std).backward()
    assert (pred.grad.abs().sum(dim=(0, 1)) > 0).all()


# --------------------------------------------------------------- fix 7 ----
@pytest.mark.parametrize("delta", [False, True])
@pytest.mark.parametrize("tok", ["token", "frame"])
def test_head_conversion_is_exact(delta, tok):
    torch.manual_seed(0)
    cfg_raw = tiny_cfg(OUTPUT_NORMALIZED=False, PREDICT_DELTA=delta, TOKENIZATION=tok)
    cfg_new = tiny_cfg(OUTPUT_NORMALIZED=True, PREDICT_DELTA=delta, TOKENIZATION=tok)
    raw = with_stats(MV.get_model(cfg_raw), cfg_raw).eval()
    with torch.no_grad():                      # non-trivial head even under delta zero-init
        raw.output_head.weight.normal_(0, 0.1)
        raw.output_head.bias.normal_(0, 0.1)
    new = MV.get_model(cfg_new).eval()
    sd = copy.deepcopy(raw.state_dict())
    assert T.convert_head_to_normalized(sd, new, log=lambda *_: None)
    new.load_state_dict(sd, strict=False)
    x = synth_tokens(cfg_raw, B=2)
    if tok == "frame":
        x = MV.seq_to_frames(x, cfg_raw.NUM_X, cfg_raw.LATENT_DIM)[:, :6]
    else:
        x = x[:, :40]
    with torch.no_grad():
        torch.testing.assert_close(new(x), raw(x), rtol=1e-4, atol=1e-5)


def test_normalized_head_outputs_on_latent_scale_at_init():
    cfg = tiny_cfg(OUTPUT_NORMALIZED=True)
    m = with_stats(MV.get_model(cfg), cfg).eval()
    with torch.no_grad():
        out = m(synth_tokens(cfg, B=2)[:, :40])
    # de-normalised by feat_std (<= 0.04): far below the ~O(1) raw-head scale
    assert out.abs().mean() < 0.1


# --------------------------------------------------------------- fix 8 ----
@pytest.mark.parametrize("fp32", [True, False])
def test_fp32_head_under_autocast(fp32):
    cfg = tiny_cfg(FP32_OUTPUT_HEAD=fp32, OUTPUT_NORMALIZED=False)
    m = MV.get_model(cfg).eval()
    x = synth_tokens(cfg, B=1)[:, :20]
    with torch.no_grad(), torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        out = m(x)
    assert out.dtype == (torch.float32 if fp32 else torch.bfloat16)


@pytest.mark.parametrize("tok", ["token", "frame"])
def test_scripted_twin_still_exports_and_matches(tok):
    # save_scripted_model() falls back to torch.jit.trace (scripting these
    # models already failed before 2026-11-05); the export must still
    # round-trip and reproduce the eager output with the new head.
    cfg = tiny_cfg(TOKENIZATION=tok, NUM_TIME=8, SEQ_LEN=80)
    m = with_stats(MV.get_model(cfg), cfg).eval()
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "m_scripted.pt")
        res = T.save_scripted_model(path, m, cfg=cfg, log=lambda *_: None)
        assert res["roundtrip_ok"], res
        loaded = torch.jit.load(path)
        x = synth_tokens(cfg, B=1)
        if tok == "frame":
            x = MV.seq_to_frames(x, cfg.NUM_X, cfg.LATENT_DIM)
        with torch.no_grad():
            torch.testing.assert_close(loaded(x), m(x), rtol=1e-4, atol=1e-5)


# --------------------------------------------------------------- fix 3 ----
def test_stratified_rollout_indices_balanced_and_deterministic():
    cfg = tiny_cfg()
    params = [5.6] * 10 + [10.0] * 3 + [17.8] * 7
    val = torch.zeros(len(params), 2, cfg.INPUT_DIM)
    for i, p in enumerate(params):
        val[i, :, cfg.LATENT_DIM + 4] = p
    idx, labels = T.stratified_rollout_indices(val, cfg, 6)
    assert sorted(labels) == sorted(["3p6"] * 2 + ["6p4"] * 2 + ["11p4"] * 2)
    idx2, _ = T.stratified_rollout_indices(val, cfg, 6)
    assert torch.equal(idx, idx2)
    assert T.param_label(12.2) == "7p8" and T.param_label(3.3) == "U3.3"


@pytest.mark.skipif(not HAVE_DECODER, reason="needs the frozen GEN3 decoder in assets/")
def test_evaluate_reports_per_param_and_ridge():
    cfg = tiny_cfg(NUM_TIME=14, SEQ_LEN=140, VAL_CONTEXT_STEPS=12, VAL_ROLLOUT_SEQS=3)
    m = with_stats(MV.get_model(cfg), cfg).eval()
    val = synth_tokens(cfg, B=3)
    idx, labels = T.stratified_rollout_indices(val, cfg, 3)
    D = cfg.NUM_X * cfg.LATENT_DIM
    ridge = torch.cat([torch.eye(D), torch.zeros(1, D)], 0)    # == persistence
    out = T.evaluate(m, val, cfg, "cpu", roll_idx=idx, roll_labels=labels,
                     ridge_A=ridge, latent_std=m.feat_std[:cfg.LATENT_DIM])
    for lab in ("3p6", "6p4", "11p4"):
        assert f"improvement_pct/{lab}" in out
        assert abs(out[f"ridge_improvement_pct/{lab}"]) < 1e-6   # identity ridge == persistence
    assert "improvement_pct_param_mean" in out and "val_tf_latent_nmse" in out


@pytest.mark.skipif(not HAVE_DECODER, reason="needs the frozen GEN3 decoder in assets/")
def test_frame_ar_loss_includes_latent_term():
    cfg = tiny_cfg(NUM_TIME=8, SEQ_LEN=80, AR_SEQS=2, AR_FRAMES=2, LATENT_LOSS_WEIGHT=1.0)
    m = with_stats(MV.get_model(cfg), cfg)
    batch = synth_tokens(cfg, B=2)
    std = m.feat_std[:cfg.LATENT_DIM]
    a = T.frame_ar_loss(m, batch, cfg, generator=torch.Generator().manual_seed(1))
    b = T.frame_ar_loss(m, batch, cfg, generator=torch.Generator().manual_seed(1),
                        latent_std=std)
    assert float(b) > float(a)


# --------------------------------------------------------------- fix 2 ----
def test_save_checkpoint_stores_ema_weights_when_promoted_on_ema():
    cfg = tiny_cfg()
    live = MV.get_model(cfg)
    ema = copy.deepcopy(live)
    with torch.no_grad():
        for p in ema.parameters():
            p.add_(1.0)
    opt = torch.optim.AdamW(live.parameters())
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "x_rollout_best.pt")
        T.save_checkpoint(path, live, opt, 5, {}, save_scripted=False,
                          log=lambda *_: None, ema_model=ema, weights_from_ema=True)
        ck = torch.load(path, map_location="cpu", weights_only=False)
        assert ck["weights_source"] == "ema"
        k = "output_head.weight"
        assert torch.equal(ck["model_state_dict"][k], ema.state_dict()[k])
        assert torch.equal(ck["raw_model_state_dict"][k], live.state_dict()[k])

        path2 = os.path.join(d, "x_latest.pt")
        T.save_checkpoint(path2, live, opt, 5, {}, save_scripted=False,
                          log=lambda *_: None, ema_model=ema)
        ck2 = torch.load(path2, map_location="cpu", weights_only=False)
        assert ck2["weights_source"] == "live"
        assert torch.equal(ck2["model_state_dict"][k], live.state_dict()[k])
        assert torch.equal(ck2["ema_state_dict"][k], ema.state_dict()[k])


# --------------------------------------------------------------- warm start
def test_trainer_defaults_to_cold_start():
    args = T.build_parser().parse_args([])
    assert args.warm_start is None


@pytest.mark.skipif(not HAVE_DECODER, reason="needs the frozen GEN3 decoder in assets/")
def test_centroid_decode_undoes_upstream_velocity_scaling():
    cfg = tiny_cfg()
    z = torch.zeros(2, 47, requires_grad=True)
    dec = torch.jit.load(
        os.environ.get("PFD_DECODER_PATH") or cfg.DECODER_SCRIPTED_PATH,
        map_location="cpu").eval()
    raw = dec.decode(z)[..., 186:189]
    # LFM:TransformLatent.py and Ordered_040_CorrectScale.py define these
    # bounds; they are NOT normalisation statistics fitted by the transformer.
    expected = raw * (0.263599 - (-0.197745)) - 0.197745
    actual = T.decode_centroid(z, cfg)
    torch.testing.assert_close(actual, expected)
    actual.sum().backward()
    assert z.grad.isfinite().all() and z.grad.abs().sum() > 0


@pytest.mark.parametrize("points", ["center", "center_plus_6", "all125", "distance_weighted"])
@pytest.mark.skipif(not HAVE_DECODER, reason="needs the frozen GEN3 decoder in assets/")
def test_velocity_units_fix_preserves_training_loss(points):
    cfg = tiny_cfg(CENTROID_LOSS_POINTS=points)
    torch.manual_seed(12)
    pred = torch.randn(2, 47) * 0.02
    tgt = torch.randn(2, 47) * 0.02
    dec = T._load_decoder("cpu", cfg)
    with torch.no_grad():
        error = (dec(pred) - dec(tgt)).reshape(2, 125, 3)
        if points == "center":
            expected = error[:, 62].norm(dim=-1).mean()
        else:
            idxs = ([62, *T.CENTROID_NEIGHBOR_TRIPLET_IDXS]
                    if points == "center_plus_6" else list(range(125)))
            weights = torch.ones(len(idxs))
            if points == "all125":
                weights[62] = cfg.CENTROID_LOSS_CENTER_WEIGHT
            elif points == "distance_weighted":
                weights = cfg.CENTROID_LOSS_CENTER_WEIGHT / (
                    1 + torch.tensor(T.CENTROID_DISTANCES))
            expected = ((error[:, idxs].norm(dim=-1) * weights).sum(-1)
                        / weights.sum()).mean()
        torch.testing.assert_close(T.centroid_velocity_loss(pred, tgt, cfg), expected)


@pytest.mark.skipif(not HAVE_DECODER, reason="needs the frozen GEN3 decoder in assets/")
def test_velocity_units_fix_preserves_spatial_training_penalty():
    cfg = tiny_cfg(TOKENIZATION="frame", NUM_X=2)
    torch.manual_seed(19)
    pred = (torch.randn(2, 2, 47) * 0.02).requires_grad_()
    raw = T._decode_raw(pred, cfg)[..., 186:189]
    expected = (raw[:, 1:] - raw[:, :-1]).square().sum(-1).mean()
    actual = T.spatial_smoothness_loss(pred, cfg)
    torch.testing.assert_close(actual, expected)
    actual.backward()
    assert pred.grad.isfinite().all() and pred.grad.abs().sum() > 0


@pytest.mark.skipif(not HAVE_DECODER, reason="needs the frozen GEN3 decoder in assets/")
def test_rollout_absolute_metrics_match_physical_reference():
    cfg = tiny_cfg(NUM_TIME=4, NUM_X=2, SEQ_LEN=8, VAL_CONTEXT_STEPS=2,
                   VAL_ROLLOUT_SEQS=2)

    class Persistence(torch.nn.Module):
        frame_native = False

        def forward(self, x, force_persistence_anchor=False):
            lat = x[..., :cfg.LATENT_DIM]
            return torch.cat([lat[:, :1], lat[:, :-1]], dim=1)

    batch = synth_tokens(cfg, B=2)
    model = Persistence()
    dec = T._load_decoder("cpu", cfg)
    truth = batch[:, 4:, :47].reshape(2, 2, 2, 47)
    last = batch[:, 2:4, :47].unsqueeze(1).expand_as(truth)
    with torch.no_grad():
        error = (dec(last) - dec(truth))[..., 186:189] * 0.461344
        out = T.evaluate(model, batch, cfg, "cpu", chunk=1)
    assert out["rollout_mse"] == pytest.approx(error.square().mean().item(), rel=2e-5)
    assert out["rollout_rmse_mps"] == pytest.approx(error.square().mean().sqrt().item())
    assert out["rollout_mae_mps"] == pytest.approx(error.abs().mean().item(), rel=2e-5)
    assert out["rollout_mean_l2_mps"] == pytest.approx(error.norm(dim=-1).mean().item())
    assert out["rollout_global_l2_mps"] == pytest.approx(
        error.square().sum(-1).mean().sqrt().item())
    assert abs(out["improvement_pct"]) < 1e-6


@pytest.mark.parametrize("units", [None, "m/s"])
def test_resume_converts_only_legacy_rollout_metric_units(tmp_path, units):
    cfg = tiny_cfg()
    model = MV.get_model(cfg)
    opt = torch.optim.AdamW(model.parameters())
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.0)
    ck = {
        "config": vars(cfg),
        "model_state_dict": model.state_dict(), "step": 12,
        "best": {"rollout_mse": 0.01, "promoted_rollout_mse": 0.02,
                 "promoted_score": 75.0, "val_tf_loss": 0.03,
                 "train_loss": 0.04, "improvement_pct": 80.0},
    }
    if units is not None:
        ck["velocity_metric_units"] = units
    path = tmp_path / "latest.pt"
    torch.save(ck, path)
    step, best, resumed, _, _ = T.load_resume_checkpoint(
        model, opt, sched, str(path), "cpu", False, {}, log=lambda *_: None)
    factor = 0.461344 ** 2 if units is None else 1.0
    assert resumed and step == 12
    assert best["rollout_mse"] == pytest.approx(0.01 * factor)
    assert best["promoted_rollout_mse"] == pytest.approx(0.02 * factor)
    assert best["promoted_score"] == 75.0
    assert best["val_tf_loss"] == 0.03 and best["train_loss"] == 0.04
    assert best["improvement_pct"] == 80.0


def test_enrichment_writes_physical_velocity_and_units(tmp_path):
    import h5py
    import numpy as np
    from data_prep import enrich_h5_with_velocity as E

    src, dst = tmp_path / "input.h5", tmp_path / "enriched.h5"
    data = np.zeros((1, 2, 2, 52), dtype="float32")
    with h5py.File(src, "w") as f:
        f.create_dataset("data", data=data)
    E.enrich_one_file(str(src), str(dst),
                      lambda z: torch.zeros(z.shape[0], 375), torch.device("cpu"),
                      workers=1)
    with h5py.File(dst) as f:
        np.testing.assert_array_equal(f["data"][:], data)
        np.testing.assert_allclose(f["centroid_velocity"][:], -0.197745)
        assert f["centroid_velocity"].attrs["units"] == "m/s"


@pytest.mark.skipif(not HAVE_DECODER, reason="needs the frozen GEN3 decoder in assets/")
def test_read_only_checkpoint_audit_uses_saved_config_and_stats(tmp_path):
    import json
    import subprocess
    import h5py

    cfg = tiny_cfg(NUM_TIME=14, SEQ_LEN=140, USE_META_COLS=False,
                   PREDICT_DELTA=True)
    model = with_stats(MV.get_model(cfg), cfg)
    path = tmp_path / "checkpoint.pt"
    torch.save({"config": vars(cfg), "model_state_dict": model.state_dict(),
                "weights_source": "ema", "step": 25}, path)
    data = synth_tokens(cfg, B=3).reshape(3, 14, 10, 52)
    with h5py.File(tmp_path / "val_80.h5", "w") as f:
        f.create_dataset("data", data=data.numpy())
        f.attrs["split_version"] = "synthetic"
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    result = subprocess.run(
        [sys.executable, os.path.join(_MOD_DIR, "evaluate_checkpoint.py"),
         "--checkpoint", str(path), "--data-dir", str(tmp_path),
         "--device", "cpu", "--rollout-seqs", "3", "--batch-size", "2"],
        capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout[result.stdout.index("{"):])
    assert report["weights_source"] == "ema"
    assert report["reference"] == "decoded_target_latents_not_raw_velocity"
    assert report["use_meta_cols"] is False
    assert report["validation_rows"] == [0, 1, 2]
    assert report["metrics"]["rollout_sequences"] == 3
    assert abs(report["metrics"]["improvement_pct"]) < 1e-4
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before


# ------------------------------------------- 2026-12 rollout recipe fix ----
def _delta_cfg(**over):
    return tiny_cfg(NUM_TIME=8, SEQ_LEN=80, PREDICT_DELTA=True,
                    DELTA_ANCHOR="persistence", DELTA_SCALE="delta", **over)


def test_delta_model_rolls_out_exact_persistence_at_init():
    # r500 lost to persistence at frame 1 (-28.7%): its absolute head has
    # to re-learn a copy of the token NUM_X positions back. The delta head
    # starts exactly AT persistence, over the whole autoregressive rollout.
    cfg = _delta_cfg()
    m = with_stats(MV.get_model(cfg), cfg).eval()
    m.set_delta_stats(torch.rand(cfg.LATENT_DIM) * 0.01 + 0.001)
    batch = synth_tokens(cfg, B=2)
    with torch.no_grad():
        out = T.rollout_frames(m, batch, cfg, ctx_frames=3, n_frames=5)
    last_ctx = batch[:, 2 * cfg.NUM_X:3 * cfg.NUM_X, :cfg.LATENT_DIM]
    torch.testing.assert_close(out, last_ctx[:, None].expand_as(out), rtol=0, atol=0)


def test_delta_head_is_scaled_by_one_frame_change_not_population_std():
    cfg = _delta_cfg()
    g = torch.Generator().manual_seed(1)
    base = torch.randn(4, 1, cfg.NUM_X, cfg.LATENT_DIM, generator=g)
    steps = torch.randn(4, cfg.NUM_TIME - 1, cfg.NUM_X, cfg.LATENT_DIM, generator=g) * 0.003
    lat = torch.cat([base, base + steps.cumsum(1)], dim=1)
    data = torch.zeros(4, cfg.NUM_TIME, cfg.NUM_X, cfg.INPUT_DIM)
    data[..., :cfg.LATENT_DIM] = lat
    data = data.reshape(4, cfg.SEQ_LEN, cfg.INPUT_DIM)
    dstd = T.compute_delta_stats(data, cfg)
    assert dstd.shape == (cfg.LATENT_DIM,)
    torch.testing.assert_close(dstd, torch.full_like(dstd, 0.003), rtol=0.2, atol=0)

    m = with_stats(MV.get_model(cfg), cfg).eval()
    m.set_delta_stats(dstd)
    assert "delta_std" in m.state_dict()
    with torch.no_grad():
        m.output_head.bias.fill_(1.0)
        x = data[:, :40]
        out = m(x)
    anchor = m._delta_anchor(x[..., :cfg.LATENT_DIM])
    torch.testing.assert_close(out - anchor, dstd.expand_as(out), rtol=1e-5, atol=1e-7)


def test_legacy_checkpoints_have_no_delta_scale_key():
    # r500 / evaluate_checkpoint.py reject unexpected state keys.
    for delta in (False, True):
        m = MV.get_model(tiny_cfg(PREDICT_DELTA=delta))
        assert "delta_std" not in m.state_dict()


def test_delta_scaled_model_exports_scripted_twin():
    cfg = _delta_cfg()
    m = with_stats(MV.get_model(cfg), cfg).eval()
    m.set_delta_stats(torch.rand(cfg.LATENT_DIM) * 0.01 + 0.001)
    with torch.no_grad():
        m.output_head.weight.normal_(0, 0.1)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "m_scripted.pt")
        res = T.save_scripted_model(path, m, cfg=cfg, log=lambda *_: None)
        assert res["roundtrip_ok"], res
        x = synth_tokens(cfg, B=1)
        with torch.no_grad():
            torch.testing.assert_close(torch.jit.load(path)(x), m(x), rtol=1e-4, atol=1e-5)
