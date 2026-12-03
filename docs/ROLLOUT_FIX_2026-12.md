# Rollout fix, 2026-12: recipe `h13_next_frame`

This change is about training on the existing v3.5 data only
(`/data/ptv-092026/train_80.h5`, `val_80.h5`). No data is regenerated.
`docs/OVERVIEW.md` describes the original code and is not authoritative here.

## What was wrong

The evidence is the r500 audit (`evaluate_checkpoint.py`, EMA checkpoint at
step 15000, 255 validation rows (85 each of 11p4/6p4/3p6), 12 context frames
and 68 forecast frames, all scored against decoded targets):

| r500 audit | value |
|---|---|
| pooled / param-mean improvement vs persistence | +80.46% / +75.68% (MSE 9.922e-5 vs 5.077e-4 (m/s)²) |
| frame 1 / frame 2 / frames 20–25 / frame 68 | **−28.65%** / +20.9% / ≈+85% / +73.95% |
| per-frame rollout MSE | 7.56e-6 at frame 1, rising to 2.12e-4 at frame 68 |
| per experiment (model vs persistence) | 11p4 2.30e-4 vs 1.17e-3 (**≈77% of all squared error**), 6p4 5.81e-5 vs 3.29e-4, 3p6 9.91e-6 vs 2.78e-5 |
| teacher-forced latent nMSE | 0.0171, vs 0.0452 for copying the previous token |
| ridge teacher | param-mean +39.37%, pooled +71.95%, **3p6 −30.64%** (worse than persistence) |
| training curve | rollout score plateaus at step 15000 while teacher-forced metrics keep improving |

### 1. Teacher forcing used information that a rollout never has (main cause)

In the legacy `next_token` mode, token *t* predicts token *t+1*, so station
*x* of frame *f+1* is predicted from the **true** stations 0…*x−1* of that
same frame. A rollout has only predicted stations at that point. Training and
scoring therefore conditioned on different information. Two consequences:

- The teacher-forced nMSE of 0.0171 overstates the model, because it mostly
  measures interpolation from true same-frame neighbours.
- The rollout is off distribution from its first frame onward. That is why
  frame 1 loses 28.65% to plain copying even though the per-token
  teacher-forced error is 2.6× below copying. It is also why the
  teacher-forced metrics keep improving after the rollout score has
  plateaued (step 15000).

### 2. The absolute output head had to relearn identity

The previous frame explains most of the next one: persistence is already
the reference. An absolute head must reproduce it from scratch, and its
errors at frame 1 are directly visible as −28.65%.

### 3. Ridge distillation pulled the model toward a weaker teacher

The ridge map is worse than persistence on 3p6 (−30.64%) and far below the
model overall (+39% vs +76% param-mean).

### 4. The AR training horizon was far shorter than the evaluated one

The old recipe trained on 2 sequences of at most 8 frames, but evaluation
runs 68 frames. Per-frame MSE grows 28× over the evaluated horizon, and
11p4, the experiment with the fastest dynamics, carries ≈77% of the error.
Token-by-token rollout made a longer horizon unaffordable: a 16-frame
rollout costs 160 forwards per sequence.

## The fix

The fix is one recipe, the arm `h13_next_frame`, which is now the
`run_train.sh` default.

| Problem | Change |
|---|---|
| 1 | `TOKEN_TARGET='next_frame'`. Attention is **block-causal over whole frames**: token (*f*, *x*) sees every token of frames ≤ *f* and predicts (*f+1*, *x*). Teacher forcing, `frame_ar_loss`, `rollout_frames`, `evaluate()` and `evaluate_checkpoint.py` now all condition on exactly the same information: whole true or predicted frames. A rollout costs **one forward per frame** (68 instead of 680 for evaluation). |
| 2 | Persistence-anchored delta head (from h12): `PREDICT_DELTA=True` and `DELTA_ANCHOR='persistence'`. The anchor is the input token itself, i.e. the same *x* one frame earlier. With `DELTA_SCALE='delta'` the head's unit is the training-split std of the one-frame latent change. The zero-initialised head **is exactly persistence** at step 0, so frame 1 starts at 0%, not below it. |
| 3 | `RIDGE_DISTILL_WEIGHT=0`. The trainer refuses ridge distillation and `AR_MODE='sched'` under `next_frame`, because both are next-token aligned (`check_token_target`). |
| 4 | Frame-AR training on **16 sequences × up to 16 frames** each step (`AR_SEQS=16`, `AR_FRAMES=16`, curriculum from 2 frames), with gradients through the fed-back predictions. This costs 16 forwards per step, fewer than the old 80 token forwards, so it is affordable. |

The other recipe settings are unchanged: preset `trial112`, latent-consistency
loss, EMA checkpoints, 20000 steps, evaluation every 500 steps on 256
stratified rollout sequences, and the same promotion and early stopping.

### Code changes

- `model_variants.py`:
  - attention takes an optional boolean block mask; the legacy path is
    still `is_causal=True`, byte for byte;
  - `BaseTransformer.next_frame` sets the mask and the input-token delta
    anchor;
  - unsupported combinations (`DELTA_ANCHOR='ridge'`, `ATTN_IMPL='mha_hint'`)
    raise an error.
- `train_production_transformer_deep_dive.py`:
  - new `Config.TOKEN_TARGET` (default `'next_token'`);
  - next-frame `teacher_forced`, `rollout_frames` and `frame_ar_loss`;
  - `check_token_target`;
  - new arm `h13_next_frame`.
- `run_train.sh`: default arm `h13_next_frame`, preset `trial112`, and a
  cold-start guard.
- `tests/test_next_frame_tokens.py` checks:
  - teacher forcing equals a one-frame rollout fed ground truth;
  - no token sees frame *f+1*;
  - the whole frame is visible within a frame;
  - exact persistence at initialisation;
  - one forward per frame;
  - rejected combinations;
  - legacy next-token behaviour and state-dict keys unchanged;
  - scripted export;
  - the `evaluate_checkpoint.py` audit of a next-frame checkpoint.

A miniature learnable check compared both modes at the same budget. Setup:
- CPU, synthetic advecting latents, 24 frames with 8 context frames;
- 64-wide two-layer model, 300 steps;
- both modes use the delta head;
- results are relative to persistence, on 32 validation sequences.

| Seed | Next-token pooled | Next-token frame 1 | Next-frame pooled | Next-frame frame 1 |
|---|---|---|---|---|
| 0 | +18.2% | +14.8% | +55.0% | +17.4% |
| 1 | +17.0% | +13.5% | +52.2% | +17.4% |
| 2 | +18.2% | +14.2% | +53.7% | +17.1% |

Next-frame trained about 6× faster (10 s vs 60 s) and rolled out about 11×
faster.

An earlier, differently configured version of the same toy gave next-token
−98.8% and next-frame −0.6% pooled. Next-frame still won by far, but it
did not beat persistence.

Treat this as evidence for the *direction* of the change only. The toy's
absolute numbers depend on its setup, and they do not predict the server
results.

## Compatibility

- **h13 must start cold.** Every existing checkpoint has a next-token
  conditioning, and all but h12 have an absolute head. `run_train.sh`
  rejects `--warm-start` for h12 and h13.
- Legacy arms and checkpoints are unchanged. A missing `TOKEN_TARGET`
  means `next_token`. `evaluate_checkpoint.py` reads `TOKEN_TARGET` from the
  checkpoint's saved config, so r500 and h13 checkpoints are audited the
  same way.
- The state-dict layout is unchanged: the mask is computed from the
  existing `time_ids`, with no new parameters or buffers.
- Under `next_frame`, `val_tf_latent_nmse` is an honest next-frame
  teacher-forced error. Compare it with the copy reference (≈0.045), **not**
  with r500's leaky 0.0171. A higher value than r500's is expected and is
  not a regression.

## Server commands

After `git pull` on `LFM-updated`:

```bash
./run_train.sh --gpu 0 --round 600 --max-hours 6
```

- Expected wall time is ≈3 h or less. r500 took 2.88 h for its 20000-step
  budget, and h13's AR step and its evaluations are cheaper.
- If the GPU runs out of memory, add `--set AR_SEQS=8`.
- The checkpoint is written to
  `saved_models/r600_h13_next_frame_rollout_best.pt`.

Then audit the checkpoint with exactly the r500 audit settings:

```bash
uv run python evaluate_checkpoint.py --checkpoint saved_models/r600_h13_next_frame_rollout_best.pt --data-dir /data/ptv-092026 --decoder assets/Model_GEN3_05_AttentionSE_absolute_best_scripted.pt --device cuda:0 --rollout-seqs 256 --batch-size 32
```

## How to judge it against r500

Compare the same audit JSON fields. All of these are decoded-target
metrics; see `docs/FDTRANSFORMER_METRICS_INVESTIGATION.md` for why they are
not raw-velocity errors.

| Criterion | r500 | success |
|---|---|---|
| frame 1 improvement vs persistence | −28.65% | **> 0%** |
| pooled improvement | +80.46% | **> +80.46%** |
| frame 68 improvement | +73.95% | **> +73.95%** |
| 11p4 rollout MSE | 2.30e-4 | **< 2.30e-4** |

If frame 1 is positive but the long-horizon numbers do not improve, the
remaining limit is model capacity or data on 11p4, not the conditioning
mismatch. That would be the next investigation, not another arm grid.

## r600 result (2026-12-03) and the follow-up schedule fix

Run: `runs/r600_h13_next_frame_gpu0_20261203_163539`. It took 35 min and
12000 steps. Early stopping fired 5000 steps after the last promotion at
step 7000. The figures are trainer evaluations on the same 255 sequences as
the audit.

| | r500 | r600 |
|---|---|---|
| frame 1 vs persistence | −28.65% | **+27.4%** |
| pooled | +80.46% | **+82.4–82.5%** |
| 3p6 / 6p4 / 11p4 | +64.4 / – / – | **+74.5 / +84.6 / +81.9** |
| last frame | +73.95% | +74.5% |
| wall time | 2.88 h | 35 min |

The conditioning fix worked. Three problems remained:

1. **The schedule was never annealed.** `run_train.sh` passed
   `--max-steps 20000`, so the cosine LR was still 3.8e-4 when early
   stopping cut the run at step 12000. Rollout had plateaued from about
   step 5500.
2. **Promotion was noise-driven.** The EMA score swung by ±3 points between
   evaluations. The h11-tuned trial112 preset uses `EMA_DECAY=0.98`, which
   averages over only about 50 steps. EMA weights beat raw weights at every
   evaluation, by 2–12 points, so more averaging helps.
3. **One-step overfitting after about 1.6 epochs.** Train TF loss kept
   falling (0.00662 → 0.00598), but val TF rose after step 1500
   (0.00636 → 0.00668). Frame-1 gain fell from 34.3% to 27.4%. The val split
   holds out flow speeds, and 3p6 and 11p4 lie outside the training speed
   range. Annealing inside the plateau limits the late high-LR drift that
   feeds this.

What changed:

- `run_train.sh`: h13 gets its own `h13` preset. It is trial112's weight
  decay, dropout and AR weight, with `EMA_DECAY=0.995` (about a 140-step
  half-life). That is long enough to average out eval noise and short
  enough to catch up within the 500-step eval interval; 0.999 could not,
  per OVERVIEW v7.19.
- `run_train.sh`: the default `--max-steps` is now 8000 for
  `h13_next_frame` (20000 for other arms), so the cosine completes inside
  the plateau. An explicit `--max-steps` or `--set` still wins.
- `train_production_transformer_deep_dive.py`: the AR memory estimate in
  the log counts one forward per frame under `next_frame`. It reported 160
  forwards and 293 GiB, which was wrong but cosmetic.

Next run: `./run_train.sh --gpu 0 --round 700 --max-hours 6`. Judge it
against r600 with the same audit command and `--checkpoint
saved_models/r700_h13_next_frame_rollout_best.pt`.

## r700 result (2026-12-03): converged, stop tuning

Run: `runs/r700_h13_next_frame_gpu0_20261203_184741`. It ran the full
8000-step budget (rc=0); there was **no early stop**. It took 25 min.

| | r600 (promoted step 7000) | r700 (promoted step 6000) |
|---|---|---|
| param-mean (promotion metric) | +80.33% | +80.16% |
| frame 1 | +27.4% | **+32.2%** |
| 3p6 / 6p4 / 11p4 | +74.5 / +84.6 / +81.9 | +74.9 / +85.9 / +79.7 |
| rollout MSE vs decoded target | ≈9.0e-5 (m/s)² | ≈9.7e-5 (m/s)² |

- The rollout metrics plateau at about +79–80% param-mean from step 2500
  on, in both runs. The differences between r600 and r700 are inside the
  ±1–3 point eval noise. The annealed schedule improved one-step accuracy
  (frame 1 +27 → +32%) but not the long rollout.
- Train and val one-step losses are about equal (≈0.0065), so the model is
  not memorising. It has reached what this data and recipe give.
- The rollout RMSE against decoded targets is ≈0.0098 m/s. The
  autoencoder's own centroid reconstruction RMSE against raw velocity is
  0.031 m/s (`docs/auto-encoder-error.md`). The forecast error is already
  about 3× smaller than the AE error, so further forecaster gains will
  barely change error against raw truth. The AE is now the bottleneck.
- The `[done] best_improvement` line reports the highest pooled score seen
  (step 2500), not the promoted checkpoint. That is a cosmetic label.

Decision: use `saved_models/r700_h13_next_frame_rollout_best.pt` (or r600's;
they are equivalent). More forecaster hyperparameter runs are not expected
to help. The remaining levers are the autoencoder's reconstruction error and
training data that covers the 3p6 and 11p4 speeds.
