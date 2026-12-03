# FDTransformer metric investigation and correction (2026-12-03)

## Result and scope

The reproducible defect is **missing inverse velocity normalization in
reporting**, compounded by an invalid comparison between different targets.
It is not evidence that another architecture or parameter sweep is needed.
This fix makes physical errors honest without silently changing training.
It does **not** establish better full-data forecasting accuracy.

Work was performed directly on the existing `LFM-updated` checkout,
starting at `44f5048`. The initial staged/unstaged `docs/auto-encoder-error.md`
and untracked `assets/r2_h11_ridge_distill_rollout_best.pt` were preserved.
Evidence: initial `git status` showed `AM docs/auto-encoder-error.md`
(staged add plus an unstaged removal of its "Reproduce" section); its mtime
(10:17:30) and `.git/index` (10:17:01) predate this investigation's start
(10:24), and no edit was made to it. It was neither staged nor modified here.
No A/B runs, results, model assets, branches, or worktrees were changed.
No training job was started on the server.

## Evidence and actual data flow

The historical `LFM` branch supplies the upstream specification missing from
the reorganized checkout:

- `TransformLatent.py`: fixed bounds `min=-0.197745`, `max=0.263599`;
  `convert(u) = (u - min) / (max - min)`.
- `og_data_prep/Ordered_040_CorrectScale.py`: applies that transform to the
  original velocity components before cube construction.
- `og_data_prep/Ordered_060_Create_Cubes_Per_Line.py`: concatenates 125
  neighbor triplets, x/y/z component interleaved, into 375 values.
- `encoder/autoencoderGEN3/models.py`: AttentionSE AE, 375 -> 250 -> 150 ->
  100 -> 47 (tanh bottleneck), reverse decoder with linear output.
- `og_data_prep/Ordered_200_precomputeAllLatent.py`: feeds those 375 scaled
  values directly to `encode`, appending `latent_1` through `latent_47`;
  it does not undo the velocity transform.
- The removed `transformer_neurIPS/tests/test_model_vs_baseline.py`
  explicitly called `FloatConverter.unconvert()` after decoding.
  The current trainer and enrichment script had omitted that operation.

The actual saved AE exposes `encode`, `decode`, and `forward`. Its
`forward` returns `(reconstruction, latent)`; `decode` alone is the correct
47 -> 375 entrypoint. It contains no velocity-scaling buffers or inverse
conversion in its graph. SHA-256 of the inspected frozen scripted asset:

```text
e6e2988e9830d76ac766936416e754a2d3a39f3c3cd3e27d285de7cc9af4106f
```

On CPU, an all-zero latent reproduces the defect without any external data:

| Output | vx | vy | vz |
|---|---:|---:|---:|
| Raw AE decode at `[186:189]`, previously labeled m/s | 0.607553 | 0.427677 | 0.428493 |
| Correct physical velocity, m/s | 0.082546 | -0.000439 | -0.000062 |

The end-to-end live path is:

```text
raw physical cube u -> scaled cube s -> frozen encoder E(s) = z
 -> H5 data[N,80,10,52]: [z(47), x, y, z_coord, t_idx, param]
 -> train-split feature standardization -> causal transformer -> predicted z
 -> frozen decoder D(z) -> inverse scaling -> physical centroid velocity
 -> compare with inverse_scaling(D(future_target_z)), NOT raw future u
```

`prepare_data.py` orders tokens time-major/x-minor, selects fixed x stations,
keeps 80 consecutive frames per window, and resets `t_idx` within each
window. The token model's teacher-forced target is the **next token**,
not next frame; frame-native models predict the next complete frame.
Rollout starts after 12 complete frames, feeds back predicted latents,
retains known coordinates/time/parameter, and scores the following 68
complete frames at the same x locations. No off-by-one error was found in
that alignment or in the persistence/ridge comparison.

Training feature means/stds come only from the training split (first up to
4096 sequences), are stored as model buffers, and normalize model inputs
and optionally outputs. They are **not** the AE's fixed physical-unit
conversion. The checkpoint audit loads saved feature statistics, never
re-fits them on validation. The dataset has no raw-velocity target or
validity-mask input to `evaluate`; every retained token is scored.
Preprocessing zero-fills missing reindexed latent rows and drops wholly
zero frames. Whether that affects actual retained tokens requires the
source data; a zero latent is not a zero physical velocity.

The v3.5 split is train `4p6,5p2,6p6,7p2,7p8,8p4,10p4`, validation
`3p6,6p4,11p4`. These are disjoint experiments, not randomly separated
windows of the same experiment. Only `6p4` is documented as held out from
both AE and transformer; `3p6` and `11p4` were seen by the AE.
The H5 files do not establish which exact encoder weight hash produced
their latent columns; decoder/encoder checkpoint identity remains a
provenance prerequisite for a raw-data oracle.

History matters: `2368b5a` already fixed latent consistency, output-head
scale/precision, EMA checkpoint selection, and validation stratification.
Those corrections were retained. CUDA uses accumulation factor **one**;
the first-microbatch-only AR term is not accidentally divided by eight on
the server. The remaining 8-frame training / 68-frame evaluation horizon,
two AR sequences in h11, detached feedback, spatial next-token objective,
and ridge-distillation weight are plausible modeling limitations, not
proven defects causing the reported result. No speculative architecture,
optimizer, or recipe changes were made.

## Why the AE table is not a forecasting threshold

`docs/auto-encoder-error.md` describes reconstruction of sampled **raw**
velocity cubes. The live trainer measures prediction of **decoded future
latents**. Even a perfect future-latent predictor gets zero live error,
while the same AE still has nonzero reconstruction error against raw truth.
The AE table therefore is not a floor that this live metric must approach
or beat. A forecast could also accidentally compensate AE reconstruction
bias; AE reconstruction is a reference, not a mathematical lower bound.

Let `f = physical_decode(pred_z) - physical_decode(target_z)` and
`a = physical_decode(target_z) - raw_u`. Then physical forecast error is
`f + a`. Its MSE includes the cross term `2 * mean(f * a)`. Neither adding
RMSEs nor subtracting AE MSE from forecast MSE recovers the true error.

A fair raw-space audit must evaluate model, persistence, and
`physical_decode(target_z)` against the **same raw target rows**, joined
by experiment, absolute source step, x/y/z, and cube ordering. It must
also use the same encoder/decoder checkpoint, physical conversion,
centroid/full-cube variable selection, validity mask, held-out split,
forecast horizon, and sample weighting. Preserve the signed errors to
measure the cross term. The current H5 lacks absolute-window start-step
provenance and raw cubes, so this cannot be reconstructed reliably by
guessing from `t_idx`.

The supplied AE table samples approximately 1000 tokens per experiment
across ten experiments; live rollout uses up to 255 sequences (85 per
validation experiment with budget 256), 68 future frames and ten stations.
Neither population, temporal scope, nor masks are established as identical.
The CSVs and generating baseline command are not in this checkout, so
their run/checkpoint provenance cannot be independently verified here.
The new audit explicitly says `decoded_target_latents_not_raw_velocity`;
it does not fabricate a raw-space score.

Metric aggregation is another distinction:

- `rollout_mse`: mean squared error over samples, future frames, x stations,
  and the three centroid components, in (m/s)^2.
- `rollout_rmse_mps`: square root of that global MSE.
- `rollout_mae_mps`: mean absolute component error.
- `rollout_mean_l2_mps`: mean per-token Euclidean velocity error (the
  historical per-epoch "L2" convention).
- `rollout_global_l2_mps`: RMS per-token Euclidean error, equal to
  `sqrt(3) * global_RMSE`, matching the AE table's centroid "Global L2".

Mean L2 is not global L2. Full-cube global L2 uses 375 components instead
of three; it must not be compared to centroid L2. Per-experiment percentage
improvement is averaged unweighted for promotion, while pooled MSE still
weights actual scored tokens. Ridge is a learned reference, not a true
ceiling; the legacy "ceiling captured" score may legitimately exceed 100%.

## Correction and compatibility

`ae_contract.py` centralizes `u = 0.461344 * decoded - 0.197745`.
`decode_centroid()` and new enriched centroid datasets apply it. Enriched
datasets now carry `units="m/s"`; old files without that attribute contain
normalized decoded values and must not be mixed with new values. The
trainer still reads the original H5 latent `data`, not enriched centroids;
no training-data rebuild is needed.

`centroid_velocity_loss()` intentionally retains AE-normalized velocity
units in **all** point-selection modes. This keeps the loss, gradients,
relative latent/ridge/AR weights, and existing optimizer states unchanged.
`train_loss`, `val_tf_loss`, and their floor checks retain that scale.
Feature normalizers and architecture are unchanged. Physical reporting,
explicit absolute metrics, and auditability change.
The optional frame-model spatial-smoothness penalty also retains its
historical normalized scale; a dedicated regression covers that path.
The existing `MAX_SANE_ROLLOUT_RMSE_MPS` promotion gate now receives actual
m/s rather than normalized values. Its configured value is unchanged,
but its effective physical threshold is corrected; this can change
promotion for extremely divergent predictions.

For historical live errors: multiply MAE/RMSE/L2 by **0.461344** and MSE
by **0.212838286336**. Do not apply that conversion again to the AE table,
which already claims physical units. Relative improvements are unchanged
apart from floating-point/denominator-epsilon effects. For example, the
recorded r500 MSE `4.658e-4` corresponds to approximately `9.914e-5`
(m/s)^2, or `0.009957` m/s RMSE **against decoded targets**, not raw truth.
That number cannot establish superiority over the AE's raw RMSE `0.030988`.

Old weights remain inference/warm-start compatible, including compiled
`_orig_mod.` state keys. Resuming an old trainer checkpoint converts its
stored best rollout-MSE values to physical units, once; new checkpoints
declare `velocity_metric_units="m/s"`. Training-loss and percentage best
values stay unchanged. Do not append mixed-unit absolute values to an old
dashboard without conversion. Pre-`2368b5a` EMA-selected checkpoints may
still contain live weights; the audit reports missing `weights_source`
as `legacy_unspecified` rather than claiming those weights are EMA.

## Training follow-up

The training-side diagnosis of the r500 numbers, and the fix (the arm
`h13_next_frame`, block-causal next-frame tokens), are in
[`ROLLOUT_FIX_2026-12.md`](ROLLOUT_FIX_2026-12.md). Audit a new checkpoint
with the command below, passing that checkpoint's path, and compare it with
r500 using the same fields.

## One server command after pulling

From the FDTransformer repository root on the server, with the existing
uv environment synced, use the existing promoted r500 artifact:

```bash
uv run python evaluate_checkpoint.py --checkpoint saved_models/r500_h11_ridge_distill_rollout_best.pt --data-dir /data/ptv-092026 --decoder assets/Model_GEN3_05_AttentionSE_absolute_best_scripted.pt --device cuda:0 --rollout-seqs 256 --batch-size 32
```

Prerequisites: the existing r500 **state-dict** checkpoint with saved config
and normalizer buffers, the matching frozen scripted decoder, and the
unchanged v3.5 `/data/ptv-092026/val_80.h5`. No warm-start asset, training
file, ridge-map fitting, wandb login, or new experiment is required. If
r500 is absent, obtain that exact existing artifact rather than silently
substituting random weights or launching training.

The command is read-only: it does not acquire a training lock, fit a
baseline, train, overwrite checkpoints, or modify A/B results. It restores
the saved architecture and input/output normalization, uses CUDA bf16
autocast/TF32 as the trainer does, selects the same stratified rollout rows,
and emits JSON including selected row IDs, checkpoint/decoder SHA-256,
weight source, split, horizon and explicit reference/units. Its
teacher-forced metrics cover **selected rows only**, unlike the trainer's
whole-validation pass. That scope is included in the report.

## Local validation and remaining limits

The full existing suite passes: **28 passed, 4 skipped** (five existing
PyTorch warnings). Failing-before regressions reproduced the wrong
physical decode, the
4.6984028x MSE overstatement, normalized enrichment, and unmigrated legacy
best metrics. The focused suite now passes, including:
all four training-point modes retaining their exact historical losses;
autograd through physical decoding; matched persistence/absolute-metric
aggregation; old/new checkpoint metric migration; and a subprocess
checkpoint audit that verifies saved config/stats and byte-for-byte
unchanged fixture files.

A cheap CPU smoke kept the real 80-frame/800-token shape, with a reduced
32-wide one-layer model: causality perturbation before the cut was zero,
and all three forward/backward optimizer steps completed.

A miniature learnable example used the actual frozen decoder, the
next-token training path, training-only feature statistics, the unchanged
centroid-plus-standardized-latent objective, and autoregressive evaluation.
Four synthetic sequences followed `z[t] = z[0] * 0.85^t`, with 12 frames,
two stations, seed 7, a 32-wide one-layer token model and 160 AdamW steps.
Objective fell from `1.234892` to `0.001048`; decoded-target rollout
MSE was `3.195e-8` versus persistence `1.858e-5` (m/s)^2. This is a
training-set learnability smoke, **not** a real validation result.
A separate synthetic raw-cube encode/decode had centroid RMSE `0.013213`
m/s while identical latent predictions scored zero, illustrating the
reference mismatch directly.

No real train/validation H5, raw cube/step mapping, baseline CSV artifacts,
or CUDA device was available locally. Consequently this investigation
cannot verify the AE table's sample alignment, quantify production
forecast error against raw truth, establish a new real-data score, or
justify a larger architecture/training optimization. Those are explicit
limits, not reasons to start another A/B sweep. First audit the existing
checkpoint with the command above.
