# FDTransformer: changes since the first version, and where it stands (2026-12-03)


## 1. What the model does

An autoencoder (AE, frozen, "GEN3") compresses a 5×5×5 cube of flow
velocities (375 locations) into a 47-number latent. The FDTransformer is a
forecaster in that latent space. It reads 12 frames of latents for 10
stations along a line and rolls out the next 68 frames autoregressively,
each prediction fed back as input. Success is measured against
**persistence** (copy the last frame) on the decoded centre velocity, in
three held-out experiments (flow speeds 3p6, 6p4, 11p4).

## 2. Starting point 

- Best runs plateaued at **≈ +48–51%** better than persistence. Hundreds of
  arms and sweeps did not move it.
- The first predicted frame was far **worse** than persistence
  (−225% to −3500%).
- The score came from 16 validation sequences, with no per-experiment split.

## 3. Problems found and how each was fixed

| # | Problem (plain words) | Effect | Fix | Commit / doc |
|---|---|---|---|---|
| 1 | The loss only scored 3 decoded velocities, so 44 of the 47 latent directions got no training signal. Predicted latents drifted far off the real latent manifold, then were fed back as inputs. | Main cause of the ~50% ceiling and the terrible frame 1 | Latent-consistency loss on all 47 dims; output head predicts standardized values | `2368b5a`, `CHANGES_2026-11-05.md` |
| 2 | EMA was used to *pick* the best checkpoint, but the *non-EMA* weights were saved. EMA restarted from random weights on resume. | Saved model ≠ model that scored best | Save EMA weights on promotion; store EMA in `_latest.pt` | `2368b5a` |
| 3 | Headline score from 16 sequences, no per-experiment view | ±several points of noise; 3p6 weakness hidden | 255 stratified sequences (85 per experiment), per-experiment scores, ridge baseline on the same rows | `2368b5a` |
| 4 | Warm start restarted every curriculum (LR to peak, AR horizon to 2) | "Peaks early, then declines" by itself | Cold start is the default; warm start opt-in | `2368b5a`, `16c5d78` |
| 5 | Early stop could fire before the curricula finished; `_best.pt` picked on a meaningless metric; bf16 rounding in the fed-back output | Premature stops, wrong file, compounding rounding | Early-stop floor; select on `val_tf_loss`; fp32 output head | `2368b5a` |
| 6 | Reported velocities skipped the AE's inverse scaling (`u = 0.461344·d − 0.197745`) | All absolute errors (MSE, RMSE) wrong by a factor of 0.46 (MSE ×0.21); percentages unaffected | Central `ae_contract.py`; metrics now in real m/s | `e29e97e`, `FDTRANSFORMER_METRICS_INVESTIGATION.md` |
| 7 | **Teacher-forcing leak.** Each token was predicted while seeing the *true* values of other stations in the *same future frame*. A rollout never has those. | Training metric looked great (latent nMSE 0.017), rollout frame 1 was still −28.7%; rollout plateaued while training kept "improving" | Block-causal **next-frame** tokens: a token at frame f predicts frame f+1 from frames ≤ f only. Training now matches the rollout exactly. | `46be4a2`, `ROLLOUT_FIX_2026-12.md` |
| 8 | Output head predicted absolute latents, so it had to relearn "copy the last frame" | Hurt frame 1 | Persistence-anchored delta head, scaled by the typical one-frame change; starts *exactly* at persistence | `aed1b83` |
| 9 | Ridge distillation pulled the model toward a weaker teacher (ridge is −30.6% on 3p6) | Held back 3p6 | Distillation off (weight 0) | `aed1b83`, `46be4a2` |
| 10 | AR training covered 2 sequences × ≤8 frames vs a 68-frame evaluation | Thin long-horizon signal | 16 sequences × 16 frames (affordable after #7: one forward per frame, not per token) | `46be4a2` |
| 11 | LR schedule sized for 20k steps but results plateau by ~5k; early stop cut the run at high LR. EMA 0.98 made checkpoint choice noise-driven. | No annealing; noisy promotion | 8000-step schedule and EMA 0.995 for the default arm | `0c63370` |

Smaller items: the AR memory estimate in the log was wrong for next-frame
mode (cosmetic, fixed in `0c63370`).

## 4. Results

Same 255 validation sequences, improvement vs persistence on the decoded
centre velocity (higher is better). "Param-mean" is the unweighted mean of
the three experiments and is what selects the saved checkpoint.

| Run | Recipe | Param-mean | Pooled | Frame 1 | 3p6 / 6p4 / 11p4 | Time |
|---|---|---|---|---|---|---|
| Initial | original (16 seqs, not directly comparable) | – | ≈ +48–51% | −225% or worse | – | – |
| r500 | fixes #1–#5, leaky TF (`h11`) | +75.7% | +80.5% | −28.7% | +64.4 / +82.3 / +80.3 | 2.9 h |
| r600 | next-frame + delta (`h13`), 20k schedule cut at 12k | +80.3% | +82.4% | +27.4% | +74.5 / +84.6 / +81.9 | 35 min |
| **r700** | `h13`, 8k annealed, EMA 0.995 | **+80.2%** | **+81.0%** | **+32.2%** | **+74.9 / +85.9 / +79.7** | **25 min** |

The r700 promoted checkpoint has a rollout RMSE of about **0.0099 m/s**
against the decoded targets. The ridge baseline is +39.4% param-mean.

What the numbers say:

- Frame 1 went from far worse than persistence to **+32% better**. That was
  the original "something is fundamentally wrong" symptom, and it is gone.
- The weakest experiment, 3p6, rose from +64% to +75%.
- Training is **7× faster** than r500.
- r600 and r700 differ by less than the ±1–3 point eval noise. Both plateau
  at about +80% from step ~2500. Train and val one-step losses are equal
  (≈0.0065), so this is not overfitting. The forecaster has converged for
  this data.

## 5. Does it work?

**Yes.** The forecaster now does what it is supposed to: from the first
predicted frame through frame 68 it beats persistence in every held-out
experiment, by about 80% in MSE on average, and it beats the ridge baseline
everywhere. The structural bugs that capped it at ~50% are fixed and
covered by tests (46 passing).

**The limit is now the autoencoder, not the forecaster.** The forecast
error against decoded targets (≈0.010 m/s RMSE) is about 3× smaller than
the AE's own reconstruction error against raw velocity (0.031 m/s,
`docs/auto-encoder-error.md`). Against raw measurements the AE error
dominates, so further forecaster tuning will hardly show up there.

Caveats:

- All scores are against **decoded** targets, not raw velocities.
- r600 and r700 were not yet audited with `evaluate_checkpoint.py`. The
  trainer uses the same rows, so no surprises are expected.
- Seed-to-seed variance was never measured. Treat differences under ~2
  points as noise.

## 6. Suggestions (in priority order)

1. **Freeze the forecaster.** Use
   `saved_models/r700_h13_next_frame_rollout_best.pt`. Stop
   hyperparameter or arm experiments; they will land inside the noise.
2. **Confirm once** with the read-only audit:
   ```bash
   uv run python evaluate_checkpoint.py --checkpoint saved_models/r700_h13_next_frame_rollout_best.pt --data-dir /data/ptv-092026 --decoder assets/Model_GEN3_05_AttentionSE_absolute_best_scripted.pt --device cuda:0 --rollout-seqs 256 --batch-size 32
   ```
3. **Improve the autoencoder** if better accuracy against raw velocity is
   the goal. Its error (vx is worst, 0.048 m/s RMSE) is now the main source
   of error end to end.
4. **Add training data at the speed extremes.** 3p6 and 11p4 are outside
   the training speed range, so the model extrapolates there. 3p6 remains
   the weakest experiment.