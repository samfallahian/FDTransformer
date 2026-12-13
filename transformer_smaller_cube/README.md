# v2 Transformer on Small-Cube Latents

> **Three-size study:** this is the **small (3×3×3)** input size. See "Version 2" in the
> root `README.md` for all three sizes (large 5×5×5, small 3×3×3, centroid only).

Status: **data built and verified; training ready** (2026-12-12).

## Design: what changes from v1 and what doesn't

| | v1 (large) | small cube |
| --- | --- | --- |
| Model | `transformer/transformer_model_v1.OrderedTransformerV1` | **the same class, unmodified** |
| Size | embed 256, 8 heads, 6 layers, dropout 0.1 (4.8M params) | same (4,772,874 params) |
| Token | 47 latents + x, y, z, relative time, parameter = 52 | 10 latents + the same 5 = **15** |
| Sequence | 80 frames × 26 x-positions = 2,080 tokens | same |
| Loss / optimiser | next-token MSE on latents; AdamW lr 1e-4, constant | same |
| Windows | `training_data.h5` / `validation_data.h5` (250k each) | **the same windows**, re-encoded (see below) |

Metadata stays in v1's raw units (x, y, z grid values, frame 0–79, parameter
such as 7.8), exactly as v1 saw it.

## Pipeline

### 1. Build the latent field: `build_latent_field.py`

This encodes every transformer grid point (26 x × 38 y × 12 z) of every source
frame with the small-cube encoder. The result is a compact field of about 7.4
GB. It also stores the centre velocity (the truth for metrics) and the stored v1
`latent_1` (used for window matching).

```bash
python transformer_smaller_cube/build_latent_field.py \
  --source-root /Users/kkreth/PycharmProjects/data/Final_Cubed_OG_Data_wLatent \
  --encoder     encoder_smaller_cube/runs/latent10_seed42_ft1/best_scripted.pt \
  --output-dir  /Users/kkreth/PycharmProjects/data/transformer_smaller_cube/field_latent10_ft1
```

Built on 2026-12-12: 10 cases × 1,200 frames in 11.5 min (disk-bound), with no
missing grid lines. Spot check (7p8, frame 777): the field latents equal a
direct encoding of the source row to within 2e-7, and the centre velocity and
v1 latent are identical.

### 2. Recover v1's windows: `index_v1_windows.py`

The v1 HDF5 files store each window's coordinates, time and parameter, but not
its start frame. For each window, the script finds the start frame whose stored
v1 `latent_1` values match the window's first frame at all 26 x-positions. It
then verifies all 80 frames, the coordinates, the relative time and the
parameter.

```bash
python transformer_smaller_cube/index_v1_windows.py \
  --v1-h5 /Users/kkreth/PycharmProjects/data/transformer_input/training_data.h5 \
  --field-dir /Users/kkreth/PycharmProjects/data/transformer_smaller_cube/field_latent10_ft1 \
  --output /Users/kkreth/PycharmProjects/data/transformer_smaller_cube/train_windows_all
python transformer_smaller_cube/index_v1_windows.py \
  --v1-h5 /Users/kkreth/PycharmProjects/data/transformer_input/validation_data.h5 \
  --field-dir /Users/kkreth/PycharmProjects/data/transformer_smaller_cube/field_latent10_ft1 \
  --windows 2000 --output /Users/kkreth/PycharmProjects/data/transformer_smaller_cube/val_windows_2000
```

Result: **all 250,000 v1 training windows** (65 s) and **2,000 of 2,000 sampled
validation windows** were verified, with 24,757–25,402 windows per flow-speed
case. This also gives the v1 datasets the provenance they lacked: every v1
training window is now traced to its source case, y/z line and start frame.

### 3. Train: `train.py`

Each epoch draws `--windows-per-epoch` windows from the pool. The defaults are
batch 8 × 4 accumulation steps (effective batch 32), constant lr 1e-4 and v1's
architecture. Each epoch writes `last.pt` (full state), `best.pt`,
`history.csv` and `summary.json`.

Console output:
- a **rainbow banner**: `TRAINING FROM SCRATCH`, `WARM START FROM CHECKPOINT …`
  (`--init-from`, weights only) or `RESUMING FROM CHECKPOINT …` (`--resume`,
  full state);
- tqdm bars for epochs, batches and validation;
- coloured lines: green for a new best, and **green or red** depending on
  whether the transformer beats persistence;
- a closing rainbow line.

Validation is teacher-forced next-token prediction, reported in m/s with the
project's four metrics for three predictors:
- **transformer**;
- **persistence** (same x, previous frame);
- **reconstruction ceiling** (the decoded true latent).

Each is reported over all predicted frames and over the final frame.

**Compute budget: this is not v1's protocol.** The checkpoint shows v1 trained
on CUDA with **effective batch 2,051** (7 × 293), 100 epochs × 250k windows,
about 25M window passes. On the M5 Max this model runs at about 6 windows/s, so
matching v1 would take about 7 weeks. Batch 16 is no faster, and batch 32 runs
out of memory. Local runs are therefore reduced-budget. For a fair paper
comparison, the large (v1) size should be re-trained at the same budget, or
this run repeated on CUDA with `--batch-size 7 --accum-steps 293 --epochs 100`.

Smoke run (64 windows per epoch, 2 epochs): 5.8 windows/s. One-step persistence
was 4.3e-3 m/s, matching v1's horizon-1 persistence (0.0043). The ceiling was
1.74e-3 m/s, matching the encoder's validation error.

**Run 1: absolute objective** (`runs/small_latent10_e50x4000`, stopped by
hand after 11 of 50 epochs, ~1.8 h). The validation latent MSE fell steadily
(1.50e-3 at epoch 9, 1.43e-3 at epoch 11). On the final frame, however, the
teacher-forced L2 was **3.35e-2 m/s against persistence's 4.22e-3: about 8×
worse**, the same ~9× gap v1 shows at horizon 1 (0.0388 vs 0.0043). Diagnosis:
the model must output the *absolute* next latent, so it has to learn the identity
copy of the previous frame through 6 layers before it can add any dynamics, and
successive frames differ only slightly. At ~3% MSE gain per epoch, 50 epochs
would not close a factor of ~65 in MSE.

**Fix: `--predict-delta`.** The head outputs a change that is added to the
same-x latent of the previous frame (the token 26 positions back, already
causally visible). Frame-0 targets have no previous frame in the window and use
the previous token instead. The head is zero-initialised, and zeroed again when
warm-starting from an absolute checkpoint, so training starts *at* persistence.
Validation loss is still the latent MSE of the final prediction, so it is
comparable across objectives.

**Two persistence baselines.** Validation logs both, plus the ceiling:

- **latent persistence** (headline, green/red on the transformer figures):
  decode the same-x latent of the previous frame. It carries the same codec error
  as the transformer, so beating it isolates what the transformer adds.
- **true persistence**: the true velocity of the same x in the previous frame.
  Beating it is the physical claim for the whole system.

With a zero delta, the transformer ties latent persistence exactly (unit test).
On the 400 validation windows, with run 1's epoch-11 weights, in m/s:

| final frame | val latent MSE | L2 | RMSE | MAE |
|---|---|---|---|---|
| run 1, absolute (epoch 11) | 1.433e-3 | 3.346e-2 | 1.932e-2 | 1.372e-2 |
| run 2 start: delta, head zeroed | 4.113e-5 | 4.389e-3 | 2.534e-3 | 1.806e-3 |
| latent persistence | n/a | 4.389e-3 | 2.534e-3 | 1.806e-3 |
| true persistence | n/a | 4.224e-3 | 2.439e-3 | 1.715e-3 |
| reconstruction ceiling | n/a | 1.795e-3 | 1.036e-3 | 6.930e-4 |

Latent persistence is only 3.9% worse than true persistence: the codec error is
strongly correlated between consecutive frames, so it largely cancels.

**Run 2: delta objective, warm-started from run 1**
(`runs/small_latent10_delta_e50x4000`, stopped by hand after 6 epochs, 750
steps). Val latent MSE stayed at the persistence level (4.12e-5 → 4.12e-5), as
did train loss. The final-frame gain over latent persistence wobbled between
−0.30% and −0.03%. **It learned nothing**, not even on the training data.

**Diagnosis: the signal is there, but the input scaling hides it.** Simple
linear predictors on the same 400 validation windows (final frame, m/s;
`/tmp/delta_diag/diag.py`, folded into the trainer since):

| Predictor | L2 | vs persistence |
|---|---|---|
| true persistence | 4.224e-3 | |
| linear extrapolation in time | 5.022e-3 | 19% worse |
| least squares, history only (last 8 changes, same x) | 3.967e-3 | 6% better |
| copy the x-1 neighbour's current-frame change (no fit) | 1.967e-3 | 53% better |
| least squares, history + x-1 neighbour | 1.837e-3 | 57% better |
| *latent space, decoded:* least squares, history (3) + neighbour | 2.096e-3 | 52% better than latent persistence; latent MSE 5.3e-6 vs 4.07e-5 |

Raw tokens put latents (std 0.03–0.07, frame-to-frame change ~0.006) next to
metadata in raw units (x std 29, rel_time std 23, y, z, param up to ~31), so the
useful signal is ~1e-4 of the input vector. x and rel_time are also redundant:
the model already adds learned x-position and time embeddings
(`transformer/transformer_model_v1.py`). On the output side, the delta head had to
produce corrections of ~0.006 in raw units. v1 builds its tokens the same way.

**Fix: `--normalize`.** It standardises every token feature (training statistics)
and expresses the output in units of the target's typical change: same-x
frame-to-frame std for frames 1–79, x-to-x std for frame-0 targets. The model
class is unchanged. Reference statistics (1,000 training windows, seeded) and the
**linear baseline** (least squares, last 3 same-x changes + the x-1 neighbour's
current-frame change) are fitted at start-up, stored in every checkpoint and
reused on resume. The linear baseline is logged at every validation. Warm-starting
or resuming across a `--normalize` mismatch is refused.

**Smoke check** (from scratch, `--normalize --predict-delta`, 3 epochs × 800
windows = 75 steps, 6.5 min; final frame, m/s):

| epoch (step) | transformer L2 | gain vs latent persistence | true persistence | linear |
|---|---|---|---|---|
| 1 (25) | 4.298e-3 | +2.08% | not beaten | 2.096e-3 |
| 2 (50) | 4.244e-3 | +3.31% | not beaten | |
| 3 (75) | 4.185e-3 | +4.64% | **beaten** (4.224e-3) | |

Scaling, not the objective, was what blocked learning. Run 2 managed −0.25%
after 750 steps; this run reaches +4.6% after 75.

**Caveat for the paper.** Most of the linear baseline's gain comes from the x-1
neighbour in the *current* frame. Teacher forcing shows the model that token's
true value; in a free-running rollout it is the model's own guess, and the first
token of each frame has no such neighbour. History alone gains ~6%.
Teacher-forced numbers will therefore flatter rollouts, so the free-running
evaluation is essential. Report the linear baseline next to both persistence
baselines.

**Run 3: delta objective + normalized scaling, from scratch** (run 1/2 weights
were learned on raw scaling and are refused; ~9.5 h on MPS):

```bash
cd /Users/kkreth/PycharmProjects/FDTransformer
caffeinate -i env PYTHONDONTWRITEBYTECODE=1 .venv-og-validation/bin/python transformer_smaller_cube/train.py \
  --field-dir   /Users/kkreth/PycharmProjects/data/transformer_smaller_cube/field_latent10_ft1 \
  --train-index /Users/kkreth/PycharmProjects/data/transformer_smaller_cube/train_windows_all.npz \
  --val-index   /Users/kkreth/PycharmProjects/data/transformer_smaller_cube/val_windows_2000.npz \
  --output-dir  transformer_smaller_cube/runs/small_latent10_delta_norm_e50x4000 \
  --predict-delta --normalize \
  --epochs 50 --windows-per-epoch 4000 --val-windows 400 \
  --batch-size 8 --accum-steps 4 --lr 1e-4 --device mps
```

If it stops, resume with the same command plus
`--resume transformer_smaller_cube/runs/small_latent10_delta_norm_e50x4000/last.pt`
(keep `--predict-delta --normalize`).

### What to watch

The final-frame line printed after each epoch:

- **Transformer figures green:** teacher-forced L2 is below latent persistence
  (~4.39e-3 m/s on the 400 validation windows); the summary line gives the gain in %.
- **True-persistence figure green:** it is also below true persistence
  (~4.22e-3 m/s), which is the physical claim.
- **Linear figure green:** it beats the least-squares baseline (~2.10e-3 m/s).
  The linear baseline is the real target: a transformer that cannot beat a
  linear model adds nothing a reviewer would accept.

The small cube's room to win at one step is about 3.9e-3 m/s for its learned
dynamics, after the 1.76e-3 encoder floor (errors add roughly in quadrature).
With `--predict-delta`, the run starts exactly at latent persistence, so the
first epochs show directly whether the model learns any dynamics at all.

### Run 3 progress (in progress, 2026-12-12)

Teacher-forced, final frame, 400 validation windows, m/s:

| epoch (step) | val latent MSE | transformer L2 | vs latent persistence |
|---|---|---|---|
| 1 (125) | 3.264e-5 | 4.052e-3 | +7.67% (beats true persistence) |
| 2 (250) | 1.576e-5 | 3.307e-3 | +24.66% |
| 3 (375) | 1.231e-5 | 3.047e-3 | +30.59% |
| 4 (500) | 1.011e-5 | 2.888e-3 | +34.19% |
| 5 (625) | 8.871e-6 | 2.788e-3 | +36.47% |
| 6 (750) | 8.106e-6 | 2.720e-3 | +38.02% |
| 7 (875) | 7.551e-6 | 2.645e-3 | +39.75% |
| 8 (1000) | 7.022e-6 | 2.580e-3 | +41.22% |

After 8 epochs (1 h 21 min), the transformer is 41% better than latent
persistence and 39% better than true persistence. It is still 23% above the
linear baseline (2.096e-3). It has closed 70% of the gap between latent
persistence and the encoder ceiling (1.795e-3); the linear model closes 88%. The
last three epochs each improved by about 0.07e-3 with no clear tapering yet, and
the val latent MSE falls ~7% per epoch. A realistic estimate for crossing the
linear baseline is epoch 15–30, inside the 50-epoch run. Train loss sits above
val loss because of training dropout and within-epoch averaging, not
overfitting; only ~32k of the 250k training windows have been seen. With 400
windows a ±1% difference is noise: treat a narrow crossing as a tie until it is
re-scored on all 2,000 validation windows.

## Is the transformer worth it over a linear model?

Not yet shown. One-step teacher-forced numbers cannot show it, because that is
exactly where a linear model is strongest.

**Why the linear baseline is so strong here**

- One teacher-forced step is close to a linear problem. Changes at neighbouring
  x positions are strongly correlated, so "copy the neighbour's change" alone is
  53% better than persistence. Least squares gets that in closed form in under a
  second.
- The linear fit is advantaged: its inputs (x-1 neighbour, last 3 changes) were
  chosen *after* the diagnostic showed what matters. The transformer has to find
  that structure in 2,080 tokens of context without being told. That is what its
  first ~1,000 steps buy.
- Wakes are known to be nearly linear. Vortex shedding is low-dimensional and
  close to periodic, which is why DMD (dynamic mode decomposition) and Koopman
  models do well on wakes. Reviewers will expect a transformer paper to beat a
  linear baseline, and may ask for DMD.
- The training cost is modest: ~1.4 h on a laptop to pass persistence by 40%,
  ~0.1% of v1's budget. The question is the payoff, not the cost.

**Where a transformer could earn its cost**

1. **Free-running rollouts.** Linear autoregressive models tend to fade to the
   mean or blow up over many steps. They also lose the neighbour shortcut, which
   becomes their own guess; history alone gives linear only ~6% over
   persistence. If the transformer keeps its skill at horizons 10–79 and linear
   does not, that is the case for it.
2. **Long context.** The transformer sees 80 frames, the linear fit 3 changes.
   Quasi-periodic shedding should reward memory of earlier cycles.
3. **Nonlinear events and different flow speeds.** One linear fit across all 10
   speed cases cannot adapt to each one (transitions, phase shifts). A
   transformer told the speed can.
4. **No hand-picked inputs.** Matching a hand-tuned linear model without the
   hand-tuning has value when the structure is unknown in advance. That is a
   weaker claim in a paper than beating it outright.

**How it will be decided**

1. **Free-running comparison, horizons 1–79:** transformer vs free-running
   linear vs persistence (both kinds). This decides it.
   - Transformer beats linear at medium or long horizons → worth it; that is
     the paper's headline.
   - Never beats linear → not worth it for this problem. That is still a
     publishable finding: for this wake at this sampling, a linear model in
     latent space matches a 4.8M-parameter transformer.
2. **Middle ground:** a small MLP on the linear baseline's inputs. MLP beats
   linear → nonlinearity matters, though maybe not attention. MLP does not →
   the one-step dynamics are essentially linear at this scale.
3. **Optional:** DMD on the latent sequences, to head off the obvious reviewer
   request.

If linear turns out to be enough, the three-size study is still publishable,
with a different and arguably more useful message.

## Not done yet

- Free-running (autoregressive) rollouts on the v1 evaluation windows, scored
  like `transformer/compare_v1_rollout.py`, against both persistence baselines
  and a free-running linear baseline. Comparing them with the
  teacher-forced numbers shows whether rollout or representation limits skill.
- A teacher-forced one-step baseline for v1 on the same validation windows.
- A large-size (v1) control trained at the same reduced budget.
- Re-score the best checkpoint on all 2,000 validation windows with a
  per-window paired bootstrap interval on the gain over each baseline.
- A small MLP on the linear baseline's inputs, and optionally DMD on the latent
  sequences (see "Is the transformer worth it over a linear model?").
