"""TOKEN_TARGET='next_frame': block-causal next-frame token model.

See docs/ROLLOUT_FIX_2026-12.md. In the legacy next-token mode, teacher
forcing predicts token (f, x_j) from the TRUE tokens (f, x_<j) of the frame
being predicted, while a rollout conditions on its own predictions there --
so even rollout frame 1 is a 10-step chain the model never trained on. In
next-frame mode every token of frame f sees all of frames <= f only and
predicts the same x at frame f+1, so teacher forcing and rollout condition on
exactly the same information.
"""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tests.test_review_fixes import (HAVE_DECODER, _MOD_DIR, synth_tokens,  # noqa: E402
                                     tiny_cfg, with_stats)
import model_variants as MV                       # noqa: E402
import train_production_transformer_deep_dive as T  # noqa: E402


def nf_cfg(**over):
    d = dict(NUM_TIME=8, SEQ_LEN=80, TOKEN_TARGET="next_frame",
             PREDICT_DELTA=True, DELTA_ANCHOR="persistence", DELTA_SCALE="delta")
    d.update(over)
    return tiny_cfg(**d)


def nf_model(cfg, trained=True, seed=0):
    torch.manual_seed(seed)
    m = with_stats(MV.get_model(cfg), cfg).eval()
    if getattr(m, "delta_scaled", False):
        m.set_delta_stats(torch.rand(cfg.LATENT_DIM) * 0.01 + 0.001)
    if trained:  # a non-trivial head, as after training
        with torch.no_grad():
            m.output_head.weight.normal_(0, 0.2)
            m.output_head.bias.normal_(0, 0.2)
    return m


def test_teacher_forcing_matches_one_frame_rollout():
    # The conditioning bug: TF must see exactly what the rollout sees.
    cfg = nf_cfg()
    m = nf_model(cfg)
    batch = synth_tokens(cfg, B=2)
    NX = cfg.NUM_X
    with torch.no_grad():
        pred, tgt = T.teacher_forced(m, batch, cfg)
        assert pred.shape == tgt.shape == (2, cfg.SEQ_LEN - NX, cfg.LATENT_DIM)
        torch.testing.assert_close(tgt, batch[:, NX:, :cfg.LATENT_DIM])
        for ctx in (1, 3, 7):
            roll = T.rollout_frames(m, batch, cfg, ctx_frames=ctx, n_frames=1)
            torch.testing.assert_close(
                roll[:, 0], pred[:, (ctx - 1) * NX:ctx * NX], rtol=1e-5, atol=1e-6)


def test_no_token_sees_the_next_frame():
    cfg = nf_cfg()
    m = nf_model(cfg)
    NX = cfg.NUM_X
    x = synth_tokens(cfg, B=2)[:, :6 * NX]
    with torch.no_grad():
        a = m(x)
        for f in range(5):
            x2 = x.clone()
            x2[:, (f + 1) * NX:, :] += 5.0
            b = m(x2)
            torch.testing.assert_close(a[:, :(f + 1) * NX], b[:, :(f + 1) * NX],
                                       rtol=0, atol=1e-6)
            assert (a[:, (f + 1) * NX:] - b[:, (f + 1) * NX:]).abs().max() > 1e-3
    assert T.probe_causality(m, cfg, "cpu")["causal"]


def test_whole_frame_is_visible_to_each_of_its_tokens():
    # Each token predicts its own x at f+1 from the WHOLE frame f, including
    # stations later in the token order.
    cfg = nf_cfg()
    m = nf_model(cfg)
    x = synth_tokens(cfg, B=1)[:, :3 * cfg.NUM_X]
    x2 = x.clone()
    x2[:, -1, :cfg.LATENT_DIM] += 1.0     # last station of the last frame
    with torch.no_grad():
        d = (m(x) - m(x2))[:, 2 * cfg.NUM_X]   # first station, same frame
    assert d.abs().max() > 1e-8     # exactly 0 under token-causal attention


def test_delta_next_frame_model_is_exact_persistence_at_init():
    cfg = nf_cfg()
    m = nf_model(cfg, trained=False)
    batch = synth_tokens(cfg, B=2)
    NX, LD = cfg.NUM_X, cfg.LATENT_DIM
    with torch.no_grad():
        pred, _ = T.teacher_forced(m, batch, cfg)
        out = T.rollout_frames(m, batch, cfg, ctx_frames=3, n_frames=5)
    torch.testing.assert_close(pred, batch[:, :-NX, :LD], rtol=0, atol=0)
    last = batch[:, 2 * NX:3 * NX, :LD]
    torch.testing.assert_close(out, last[:, None].expand_as(out), rtol=0, atol=0)


class _CountCalls(torch.nn.Module):
    def __init__(self, inner):
        super().__init__()
        self.inner = inner
        self.calls = 0

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.inner, name)

    def forward(self, x, **kw):
        self.calls += 1
        return self.inner(x, **kw)


def test_rollout_and_ar_loss_take_one_forward_per_frame():
    cfg = nf_cfg(AR_FRAMES=4, AR_SEQS=2, LATENT_LOSS_WEIGHT=0.0)
    m = _CountCalls(nf_model(cfg))
    batch = synth_tokens(cfg, B=2)
    with torch.no_grad():
        out = T.rollout_frames(m, batch, cfg, ctx_frames=2, n_frames=6)
    assert out.shape == (2, 6, cfg.NUM_X, cfg.LATENT_DIM)
    assert m.calls == 6

    m.calls = 0
    m.train()
    loss = T.frame_ar_loss(m, batch, cfg, generator=torch.Generator().manual_seed(0))
    assert m.calls == 4 and torch.isfinite(loss)
    loss.backward()
    assert m.inner.output_head.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("over", [dict(DELTA_ANCHOR="ridge"), dict(ATTN_IMPL="mha_hint")])
def test_unsupported_next_frame_combinations_are_rejected(over):
    with pytest.raises((ValueError, NotImplementedError)):
        MV.get_model(nf_cfg(**over))


def test_ridge_distillation_is_rejected_for_next_frame_training():
    with pytest.raises(ValueError):
        T.check_token_target(nf_cfg(RIDGE_DISTILL_WEIGHT=0.5))
    with pytest.raises(ValueError):
        T.check_token_target(nf_cfg(AR_MODE="sched"))
    T.check_token_target(nf_cfg(RIDGE_DISTILL_WEIGHT=0.0, AR_MODE="frame_ar"))


def test_legacy_next_token_model_is_unchanged():
    # Default stays next-token; r500-style checkpoints keep their meaning.
    assert T.Config.TOKEN_TARGET == "next_token"
    cfg = tiny_cfg(NUM_TIME=8, SEQ_LEN=80)
    m = nf_model(cfg)
    assert not getattr(m, "next_frame", False)
    assert set(m.state_dict()) == set(nf_model(nf_cfg(DELTA_SCALE="feat")).state_dict())
    batch = synth_tokens(cfg, B=2)
    with torch.no_grad():
        pred, tgt = T.teacher_forced(m, batch, cfg)
        roll = T.rollout_frames(m, batch, cfg, ctx_frames=3, n_frames=1)
    assert pred.shape[1] == cfg.SEQ_LEN - 1
    # Legacy: the first token of rollout frame 1 equals TF; the rest of the
    # frame is conditioned on predicted (not true) neighbours.
    torch.testing.assert_close(roll[:, 0, 0], pred[:, 3 * cfg.NUM_X - 1], rtol=1e-5, atol=1e-6)


def test_next_frame_model_exports_scripted_twin(tmp_path):
    cfg = nf_cfg()
    m = nf_model(cfg)
    path = str(tmp_path / "m_scripted.pt")
    res = T.save_scripted_model(path, m, cfg=cfg, log=lambda *_: None)
    assert res["roundtrip_ok"], res
    x = synth_tokens(cfg, B=1)[:, :5 * cfg.NUM_X]
    with torch.no_grad():
        torch.testing.assert_close(torch.jit.load(path)(x), m(x), rtol=1e-4, atol=1e-5)


@pytest.mark.skipif(not HAVE_DECODER, reason="AE decoder asset not present")
def test_audit_scores_next_frame_checkpoint_at_persistence(tmp_path):
    import json
    import subprocess
    import h5py

    cfg = nf_cfg(NUM_TIME=14, SEQ_LEN=140)
    model = nf_model(cfg, trained=False)
    path = tmp_path / "checkpoint.pt"
    torch.save({"config": vars(cfg), "model_state_dict": model.state_dict(),
                "weights_source": "ema", "step": 25}, path)
    data = synth_tokens(cfg, B=3).reshape(3, 14, 10, 52)
    with h5py.File(tmp_path / "val_80.h5", "w") as f:
        f.create_dataset("data", data=data.numpy())
    result = subprocess.run(
        [sys.executable, os.path.join(_MOD_DIR, "evaluate_checkpoint.py"),
         "--checkpoint", str(path), "--data-dir", str(tmp_path),
         "--device", "cpu", "--rollout-seqs", "3", "--batch-size", "2"],
        capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    metrics = json.loads(result.stdout[result.stdout.index("{"):])["metrics"]
    assert abs(metrics["improvement_pct"]) < 1e-4
    assert abs(metrics["improvement_pct_frame1"]) < 1e-4


def test_default_run_train_arm_is_the_next_frame_recipe():
    import re
    with open(os.path.join(_MOD_DIR, 'run_train.sh')) as f:
        arm = re.search(r'^ARM="([^"]+)"', f.read(), re.M).group(1)
    ov = T.resolve_arm(arm)['overrides']
    assert ov['TOKEN_TARGET'] == 'next_frame'
    assert ov['PREDICT_DELTA'] is True and ov['DELTA_ANCHOR'] == 'persistence'
    assert ov['DELTA_SCALE'] == 'delta' and ov['RIDGE_DISTILL_WEIGHT'] == 0.0
    assert ov['AR_MODE'] == 'frame_ar' and ov['AR_SEQS'] >= 16 and ov['AR_FRAMES'] >= 16
    cfg = tiny_cfg(**ov)
    T.check_token_target(cfg)


def _dry_run(tmp_path, *args):
    import subprocess
    for name in ("train_80.h5", "val_80.h5"):
        (tmp_path / name).write_bytes(b"")
    r = subprocess.run([os.path.join(_MOD_DIR, 'run_train.sh'), '--dry-run', '--no-wandb',
                        '--round', '9999', '--data-dir', str(tmp_path), *args],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    return next(l for l in r.stdout.splitlines() if l.strip().startswith('command'))


@pytest.mark.skipif(not HAVE_DECODER, reason="launcher pre-flight needs the decoder")
def test_h13_launcher_anneals_within_the_plateau_and_smooths_promotion(tmp_path):
    # r600: rollout plateaued by ~7k steps, early stop cut a 20k cosine at
    # LR 3.8e-4, and EMA 0.98 (~50-step window) made promotion noise-driven.
    cmd = _dry_run(tmp_path)
    assert '--max-steps 8000' in cmd
    assert 'EMA_DECAY=0.995' in cmd and 'EMA_DECAY=0.98 ' not in cmd + ' '
    # an explicit --max-steps / --set still wins
    cmd = _dry_run(tmp_path, '--max-steps', '12000', '--set', 'EMA_DECAY=0.99')
    assert '--max-steps 12000' in cmd and cmd.rstrip().endswith('EMA_DECAY=0.99')


def test_ar_memory_estimate_counts_one_forward_per_frame_under_next_frame():
    nf = tiny_cfg(TOKEN_TARGET='next_frame', AR_FRAMES=16)
    nt = tiny_cfg(TOKEN_TARGET='next_token', AR_FRAMES=16)
    assert T.ar_retained_forwards(nf) == 16
    assert T.ar_retained_forwards(nt) == 16 * nt.NUM_X
