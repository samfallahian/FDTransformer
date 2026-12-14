# v2 Transformer on Small-Cube Latents

> **Three-size study:** this is the **small (3×3×3)** input size. See "Version 2" in the
> root `README.md` for all three sizes (large 5×5×5, small 3×3×3, singleton 1×1×1 in
> `transformer_singleton/`).

Status: **run 3 trained (50 epochs); free-running rollouts scored on v1's evaluation windows** (2026-12-13).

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

### Run 3 result (complete, 2026-12-13)

`runs/small_latent10_delta_norm_e50x4000`: 50 epochs × 4,000 windows = 6,250
steps, 8 h 18 min on MPS; best epoch 50 (still improving slowly). Teacher-forced,
final frame, 400 validation windows, m/s:

| epoch (step) | val latent MSE | transformer L2 | vs latent persistence | ratio to linear |
|---|---|---|---|---|
| 1 (125) | 3.264e-5 | 4.052e-3 | +7.67% | 1.933 |
| 8 (1000) | 7.022e-6 | 2.580e-3 | +41.22% | 1.231 |
| 15 (1875) | 4.733e-6 | 2.231e-3 | +49.16% | 1.065 |
| 25 (3125) | 3.924e-6 | 2.117e-3 | +51.76% | 1.010 |
| 35 (4375) | 3.510e-6 | 2.087e-3 | +52.45% | 0.996 |
| 50 (6250) | 3.160e-6 | **2.073e-3** | **+52.76%** | **0.989** |

Persistence: latent 4.389e-3, true 4.224e-3; linear 2.096e-3; ceiling 1.795e-3.
Teacher-forced, the transformer levels off **level with the linear baseline**
(about 1% better from epoch 35, within the ±1% noise of 400 windows). It has closed 89% of
the gap between latent persistence and the encoder ceiling. One step with true
context is the setting where linear is strongest (see below), so this tie was
expected. The free-running rollouts settle the question.

## Free-running rollouts: `rollout.py`

Same protocol and the **same windows** as v1's `transformer/compare_v1_rollout.py`
(`evaluation_all_frames_1000.h5`, v1's `sample_indices`, seed 42; the summary
checks the indices against v1's). Each frame is generated token by token from
the model's own predictions, and every horizon is scored against the physical
original centroid velocities with v1's rollout metrics. The evaluation windows
were mapped into the latent field first (`index_v1_windows.py` →
`eval_windows_1000.npz`, 1,000/1,000 verified).

- **Methods:** the transformer (free-running); the linear baseline, free-running,
  where the x-1 neighbour in the frame being generated is now its own guess;
  latent persistence (decoded last observed latent, the small-cube analogue of v1's
  `fixed_persistence`); true persistence (last observed physical velocity); the
  ceiling (decoded true latent). v1's own rollout curve is read from
  `performance_experiments/` for the same setting.
- **Confidence intervals:** a paired bootstrap over windows (2,000 resamples) gives
  a 95% interval on the transformer's error ratio to each baseline at every horizon.
- **Speed:** a key/value cache reuses the model's own weights; a unit test checks
  it against the full forward pass. 60→20 on 1,000 windows takes 4.2 min on MPS;
  1→79 on 100 windows takes 1 min.
- **Leak test:** replacing every frame after the context with ×100 noise leaves
  both rollouts bit-identical.

Centroid L2 (m/s) vs physical originals, run 3 epoch-50 checkpoint
(`rollouts/delta_norm_e50_ctx60_h20_n1000`, 1,000 windows):

| 60 → 20 | transformer | linear | latent pers. | true pers. | ceiling | v1 (5×5×5) | ratio to linear [95% CI] |
|---|---|---|---|---|---|---|---|
| h=1 | **4.113e-3** | 4.390e-3 | 4.479e-3 | 4.239e-3 | 1.844e-3 | 3.884e-2 | 0.937 [0.929, 0.945] |
| h=2 | **5.720e-3** | 6.678e-3 | 6.775e-3 | 6.743e-3 | 1.848e-3 | 3.693e-2 | 0.857 [0.847, 0.867] |
| h=5 | **7.908e-3** | 1.146e-2 | 1.146e-2 | 1.167e-2 | 1.839e-3 | 3.376e-2 | 0.690 [0.677, 0.704] |
| h=10 | **9.604e-3** | 1.822e-2 | 1.793e-2 | 1.828e-2 | 1.847e-3 | 3.186e-2 | 0.527 [0.512, 0.544] |
| h=20 | **1.299e-2** | 3.049e-2 | 2.973e-2 | 3.016e-2 | 1.824e-3 | 3.243e-2 | 0.426 [0.413, 0.440] |

`rollouts/delta_norm_e50_ctx1_h79_n100` (v1's 100 windows, 1 observed frame):

| 1 → 79 | transformer | linear | latent pers. | true pers. | v1 (5×5×5) | ratio to linear [95% CI] |
|---|---|---|---|---|---|---|
| h=1 | 4.328e-3 | 4.412e-3 | 4.412e-3 | **4.184e-3** | 3.150e-2 | 0.981 [0.949, 1.014] |
| h=5 | **8.528e-3** | 1.132e-2 | 1.132e-2 | 1.166e-2 | 4.562e-2 | 0.754 [0.693, 0.820] |
| h=10 | **1.007e-2** | 1.743e-2 | 1.743e-2 | 1.789e-2 | 4.460e-2 | 0.578 [0.513, 0.668] |
| h=20 | **1.267e-2** | 2.766e-2 | 2.766e-2 | 2.823e-2 | 4.420e-2 | 0.458 [0.414, 0.512] |
| h=40 | **1.813e-2** | 4.042e-2 | 4.040e-2 | 4.081e-2 | 4.368e-2 | 0.449 [0.417, 0.484] |
| h=60 | **2.126e-2** | 4.435e-2 | 4.433e-2 | 4.455e-2 | 5.902e-2 | 0.479 [0.447, 0.515] |
| h=79 | **2.495e-2** | 4.508e-2 | 4.506e-2 | 4.521e-2 | 3.965e-2 | 0.554 [0.506, 0.603] |

(With one observed frame the linear model has no history, so it reduces to
latent persistence.)

`rollouts/delta_norm_e50_ctx1_h79_n1000` (all 1,000 windows, 1 observed frame,
9.2 min; v1 was only run on 100 of these, so it is not repeated here):

| 1 → 79 | transformer | linear = latent pers. | true pers. | ceiling | ratio to linear [95% CI] |
|---|---|---|---|---|---|
| h=1 | 4.297e-3 | 4.461e-3 | **4.228e-3** | 1.873e-3 | 0.963 [0.953, 0.974] |
| h=2 | **6.140e-3** | 6.771e-3 | 6.765e-3 | 1.876e-3 | 0.907 [0.893, 0.921] |
| h=5 | **8.485e-3** | 1.159e-2 | 1.180e-2 | 1.871e-3 | 0.732 [0.714, 0.751] |
| h=10 | **1.005e-2** | 1.823e-2 | 1.859e-2 | 1.876e-3 | 0.551 [0.536, 0.567] |
| h=20 | **1.336e-2** | 3.003e-2 | 3.049e-2 | 1.865e-3 | 0.445 [0.433, 0.457] |
| h=40 | **1.947e-2** | 4.338e-2 | 4.364e-2 | 1.854e-3 | 0.449 [0.436, 0.462] |
| h=60 | **2.467e-2** | 4.816e-2 | 4.825e-2 | 1.844e-3 | 0.512 [0.495, 0.530] |
| h=79 | **2.849e-2** | 4.904e-2 | 4.911e-2 | 1.824e-3 | 0.581 [0.564, 0.599] |

The 1,000-window run confirms the 100-window one with tighter intervals: every
interval is below 1, and true persistence wins only at h=1 (by 1.6%).

**Figures** (`plot_results.py`; PNG + PDF in `figures/`):

![Forecast error after 60 observed frames](figures/fig2_rollout_60to20.png)

![Forecast error from a single observed frame](figures/fig1_rollout_1to79.png)

![Transformer error relative to the free-running linear model](figures/fig3_ratio_to_linear.png)

![Forecast error 1 and 20 frames ahead](figures/fig5_headline.png)

![Training progress, runs 1-3](figures/fig4_training_curves.png)

fig5 also carries the Large 5×5×5 (retrained). fig6 (small vs large, both
settings, paired ratio) and fig7 (per-window paired scatter, divergent windows
circled) are shown in "Large 5×5×5 (retrained): free-running rollouts" below. Input size
is drawn as a one-hue blue ramp (small `#257de0`, large `#0e3d7e`, `#84b9f3`
reserved for the singleton size), validated as an ordinal palette.

Regenerate after any new rollout or run (about 6 s, CPU only, reads committed
results only; figures are overwritten):

```bash
cd /Users/kkreth/PycharmProjects/FDTransformer
.venv-og-validation/bin/python transformer_smaller_cube/plot_results.py
```

**Reading**

1. **Free-running, the transformer beats every baseline at every horizon after
   the first**, and the margin grows with horizon. At 60→20 it is 6% below linear
   at h=1 and 57% below at h=20, with tight intervals (1,000 windows). The only
   exception is h=1 with a single observed frame, where true persistence is lower
   (4.23e-3 vs 4.30e-3 on 1,000 windows, 1.6%; less than the encoder's error).
2. **The linear model's teacher-forced strength disappears free-running.** Once the
   x-1 neighbour is its own guess, it tracks latent persistence almost exactly. Its
   teacher-forced 52% gain came from the true neighbour, as predicted. The
   transformer keeps real skill: about 4% better than linear at h=1 in each setting
   (60-frame and 1-frame context), and growing.
3. **Against v1 (same windows, same metrics):** the small cube is 9.4× lower at h=1
   (4.11e-3 vs 3.88e-2) and 2.5× lower at h=20 for 60→20. For 1→79 it is
   1.6–7× lower across horizons. v1 is worse than persistence until about h=40.
   v1's large error comes from its raw-scaled absolute objective, not its
   larger cube. A fair large-vs-small claim needs v1 retrained with
   `--predict-delta --normalize` at the same budget (roadmap 6).
4. **Error growth:** the transformer's error grows slowly and roughly linearly
   (4e-3 → 2.5e-2 over 79 frames), while persistence saturates near 4.5e-2 by
   h≈50. The transformer is still 45% below it at h=79.
5. **The worth-it question:** on the evidence so far, yes. In free-running
   forecasting, the setting that matters, the transformer roughly halves the
   error of both the linear model and persistence from h≈10 on. The MLP and DMD
   baselines remain useful to show that a nonlinear model is needed, but this is
   no longer a near-tie.

Commands (run 3 checkpoint; outputs refuse to overwrite):

```bash
cd /Users/kkreth/PycharmProjects/FDTransformer
D=/Users/kkreth/PycharmProjects/data/transformer_smaller_cube
# once: map v1's evaluation windows into the latent field
.venv-og-validation/bin/python transformer_smaller_cube/index_v1_windows.py \
  --v1-h5 /Users/kkreth/PycharmProjects/data/evaluation_all_frames_1000.h5 \
  --field-dir $D/field_latent10_ft1 --output $D/eval_windows_1000
# 60 observed -> 20 generated, all 1,000 windows (v1's main setting)
.venv-og-validation/bin/python transformer_smaller_cube/rollout.py \
  --checkpoint transformer_smaller_cube/runs/small_latent10_delta_norm_e50x4000/best.pt \
  --field-dir $D/field_latent10_ft1 --eval-index $D/eval_windows_1000.npz \
  --eval-h5 /Users/kkreth/PycharmProjects/data/evaluation_all_frames_1000.h5 \
  --output-dir transformer_smaller_cube/rollouts/delta_norm_e50_ctx60_h20_n1000 \
  --context-frames 60 --horizons 20 --samples 1000 --batch-size 50 --device mps
# 1 observed -> 79 generated: --context-frames 1 --horizons 79 --samples 100 (v1's windows) or 1000
```

## The Large 5×5×5 (retrained) at the same settings (roadmap 6)

**Naming.** "Large 5×5×5 (retrained)" is the 5×5×5 size retrained here with run
3's settings. It is not **v1 (published)**, the original 5×5×5 model trained with
v1's protocol (100 epochs × 250,000 windows on CUDA); that appears in the figures
as the dashed "v1" reference. Earlier commits called this model the "large
control"; its run and rollout directories keep the `large_` prefix.

**Why.** The small cube beats v1 by 2.5–9× free-running, but the two differ in
more than input size. v1 was trained on CUDA with raw-scaled tokens and the
absolute objective; run 3 used `--predict-delta --normalize` on a Mac budget. To
attribute any difference to **input size**, the 5×5×5 model must be retrained
with everything else equal.

**What is held identical**

| | small (run 3) | Large 5×5×5 (retrained) |
|---|---|---|
| Latents | 10, v2 small-cube encoder (3×3×3 → 10) | **47, v1's stored latents** (5×5×5 → 47), as v1 used |
| Model | `OrderedTransformerV1`, embed 256, 8 heads, 6 layers | same; token width 52 (4.79M params) |
| Objective / scaling | `--predict-delta --normalize` | same |
| Windows | v1's 250k train / 2k val / 1k eval windows | **the same index files** |
| Truth, presence, grid | `centre.npy`, `present.npy` | **bit-identical** (checked on 7p8) |
| Budget | 50 epochs × 4,000 windows, batch 8 × 4, lr 1e-4, MPS | same (~8.3 h at 6.3 windows/s) |
| Evaluation | `rollout.py`, 60→20 and 1→79, same windows | same |

**How the field is built.** `build_latent_field.py --latent-source stored` reads
v1's `latent_1`–`latent_47` straight from each source row (no encoding). It uses
v1's scripted autoencoder only as the decoder for metrics, and records
`centre_index` 186 (the centre among v1's 375 outputs; small cube: 39 of 81).
A decoder check on 2,000 random grid points reports the centre reconstruction
error: 5.8e-4 m/s on 7p8, v1's known codec quality. The first latent equals the
stored `v1_latent1` exactly. ~30 s per case, ~27 GB on disk.

**Smoke check** (7p8 windows only, 14 steps, MPS): 6.3 windows/s;
+1.06% vs latent persistence at step 14. Teacher-forced references for the large
cube: latent persistence 4.36e-3, **linear 1.12e-3** (small: 2.10e-3), ceiling
5.6e-4. The better codec gives the large cube a much stronger linear baseline,
so its bar is higher.

**Commands** (build once, ~5 min; then train, ~8.3 h):

```bash
cd /Users/kkreth/PycharmProjects/FDTransformer
# 1. Large-cube latent field from the stored v1 latents (~5 min, ~27 GB)
env PYTHONDONTWRITEBYTECODE=1 .venv-og-validation/bin/python transformer_smaller_cube/build_latent_field.py \
  --latent-source stored \
  --source-root /Users/kkreth/PycharmProjects/data/Final_Cubed_OG_Data_wLatent \
  --encoder     transformer/Model_GEN3_05_AttentionSE_absolute_best_scripted.pt \
  --output-dir  /Users/kkreth/PycharmProjects/data/transformer_smaller_cube/field_v1_latent47

# 2. Train the Large 5×5×5 (retrained) with run 3's exact settings (~8.3 h)
caffeinate -i env PYTHONDONTWRITEBYTECODE=1 .venv-og-validation/bin/python transformer_smaller_cube/train.py \
  --field-dir   /Users/kkreth/PycharmProjects/data/transformer_smaller_cube/field_v1_latent47 \
  --train-index /Users/kkreth/PycharmProjects/data/transformer_smaller_cube/train_windows_all.npz \
  --val-index   /Users/kkreth/PycharmProjects/data/transformer_smaller_cube/val_windows_2000.npz \
  --output-dir  transformer_smaller_cube/runs/large_latent47_delta_norm_e50x4000 \
  --predict-delta --normalize \
  --epochs 50 --windows-per-epoch 4000 --val-windows 400 \
  --batch-size 8 --accum-steps 4 --lr 1e-4 --device mps
```

Resume after an interruption: the same training command plus
`--resume transformer_smaller_cube/runs/large_latent47_delta_norm_e50x4000/last.pt`.

### Large 5×5×5 (retrained): training result (complete, 2026-12-13)

`runs/large_latent47_delta_norm_e50x4000`, from scratch, 50 epochs × 4,000
windows, 6,250 steps, 8 h 26 min on MPS (~6.5 windows/s). Best epoch is 50
(val latent MSE 8.83e-7). Teacher-forced, final frame, 400 val windows, m/s:

| | Large 5×5×5 (retrained) | small 3×3×3 (run 3) |
|---|---|---|
| Transformer L2 / RMSE / MAE | **1.299e-3** / 7.50e-4 / 4.33e-4 | 2.073e-3 / 1.20e-3 / 7.76e-4 |
| Latent persistence L2 | 4.246e-3 | 4.389e-3 |
| True persistence L2 | 4.224e-3 | 4.224e-3 |
| Linear L2 | 1.064e-3 | 2.096e-3 |
| Ceiling (codec) L2 | 4.62e-4 | 1.79e-3 |
| Gain over latent persistence | +69.4% | +52.8% |
| Ratio to linear | 1.22 (linear ahead) | 0.99 (tie) |
| Transformer / ceiling | 2.8× | 1.16× |

**Reading.**
- In m/s the Large 5×5×5 (retrained) is 37% lower than the small cube, and both clear
  both persistence baselines by a wide margin.
- Teacher-forced, it does **not** reach its own linear baseline. v1's codec is
  about 4× more accurate (ceiling 4.6e-4 against 1.8e-3), which makes linear
  extrapolation in its latent space very strong.
- The small cube sits within 16% of its ceiling; the large one is still 2.8×
  above its ceiling. So the large model has more headroom left, and it was
  still improving at epoch 50 (final-frame L2 1.34e-3 at epoch 40, 1.30e-3 at
  epoch 50). It is under-trained at this budget, not saturated.
- The val-loss numbers (latent MSE, e-6/e-7) are **not** comparable between the
  two sizes: the latent spaces differ. Compare sizes only on the m/s lines.
- The deciding test is free-running, where the small cube went from a
  teacher-forced tie to beating linear by more than 2× at h20.

**Rollout commands** (same protocol, windows and settings as the small-cube
rollouts; tqdm and coloured per-horizon table, rainbow banners; each refuses to
overwrite an existing output directory):

```bash
cd /Users/kkreth/PycharmProjects/FDTransformer
D=/Users/kkreth/PycharmProjects/data/transformer_smaller_cube
# 60 observed -> 20 generated, 1,000 windows
caffeinate -i env PYTHONDONTWRITEBYTECODE=1 .venv-og-validation/bin/python transformer_smaller_cube/rollout.py \
  --checkpoint transformer_smaller_cube/runs/large_latent47_delta_norm_e50x4000/best.pt \
  --field-dir $D/field_v1_latent47 --eval-index $D/eval_windows_1000.npz \
  --eval-h5 /Users/kkreth/PycharmProjects/data/evaluation_all_frames_1000.h5 \
  --output-dir transformer_smaller_cube/rollouts/large_delta_norm_e50_ctx60_h20_n1000 \
  --context-frames 60 --horizons 20 --samples 1000 --batch-size 50 --device mps
# 1 observed -> 79 generated: same command with --context-frames 1 --horizons 79,
# --samples 100 (v1's windows) and 1000, into large_delta_norm_e50_ctx1_h79_n100 / _n1000
```

**Then:** extend `plot_results.py` with small-vs-large comparison figures.

**How to read the outcome**

- **Large beats small free-running** → the extra neighbourhood (and the better
  codec) helps once training is fixed. v1's poor numbers were the training setup,
  not the input size.
- **Small matches or beats large** → a 3×3×3 neighbourhood carries what the
  dynamics need. That is a strong case for the cheaper input, and for trying the
  centroid-only size next.
- **Either way**, the published v1 comparison becomes a controlled one: same
  model, objective, scaling, windows, budget and metrics, with only the input
  size (and its codec) changed.

### Large 5×5×5 (retrained): free-running rollouts (complete, 2026-12-13)

Scored with `rollout.py` on v1's evaluation windows, with the same protocol and
settings as the small-cube rollouts:
`rollouts/large_delta_norm_e50_ctx60_h20_n1000` (8 min),
`rollouts/large_delta_norm_e50_ctx1_h79_n100` and
`rollouts/large_delta_norm_e50_ctx1_h79_n1000` (8 min). v1 window identity is
verified for the two settings v1 itself ran (60→20 n=1000, 1→79 n=100). Every
comparison with the small cube is **paired**: the same windows, with a 95%
bootstrap interval from 2,000 resamples of windows. Centroid L2, m/s.

**60 observed → 20 forecast (1,000 windows)**

| h | small 3×3×3 | large 5×5×5 | large ÷ small [95% CI] | without divergent | large's linear | true persistence | v1 as published |
|---|---|---|---|---|---|---|---|
| 1 | 4.113e-3 | **3.770e-3** | **0.917** [0.907, 0.926] | 0.917 | 4.109e-3 | 4.239e-3 | 3.884e-2 |
| 5 | 7.908e-3 | 7.951e-3 | 1.005 [0.996, 1.014] | 1.005 | 1.096e-2 | 1.167e-2 | |
| 10 | **9.604e-3** | 1.040e-2 | 1.083 [1.026, 1.179] | 1.036 | 1.680e-2 | 1.828e-2 | |
| 20 | **1.299e-2** | 2.073e-2 | 1.596 [1.044, 2.361] | 1.058 | 2.828e-2 | 3.016e-2 | 3.243e-2 |

**1 observed → 79 forecast (1,000 windows)**

| h | small 3×3×3 | large 5×5×5 | large ÷ small [95% CI] | without divergent | large's linear (= latent pers.) | true persistence |
|---|---|---|---|---|---|---|
| 1 | 4.296e-3 | **4.056e-3** | **0.944** [0.933, 0.955] | 0.945 | 4.253e-3 | 4.228e-3 |
| 2 | 6.140e-3 | 6.113e-3 | 0.996 [0.986, 1.006] | 0.996 | 6.773e-3 | 6.765e-3 |
| 5 | **8.485e-3** | 8.695e-3 | 1.025 [1.015, 1.035] | 1.025 | 1.180e-2 | 1.180e-2 |
| 10 | **1.005e-2** | 1.030e-2 | 1.025 [1.015, 1.035] | 1.025 | 1.858e-2 | 1.859e-2 |
| 20 | **1.336e-2** | 1.393e-2 | 1.043 [1.029, 1.056] | 1.041 | 3.048e-2 | 3.049e-2 |
| 40 | **1.947e-2** | 2.068e-2 | 1.062 [1.042, 1.082] | 1.061 | 4.364e-2 | 4.364e-2 |
| 60 | **2.467e-2** | 2.908e-2 | 1.179 [1.068, 1.367] | 1.084 | 4.824e-2 | 4.825e-2 |
| 79 | **2.849e-2** | 4.809e-2 | 1.688 [1.104, 2.447] | 1.117 | 4.911e-2 | 4.911e-2 |

The 1→79 n=100 run (v1's windows) agrees: ratio 0.94 at h1, 1.04 at h20 and
1.12 at h79, with no divergent window among those 100.

![Small vs large, identical training, free-running on identical windows](figures/fig6_small_vs_large.png)

![Per-window final-horizon error, large vs small](figures/fig7_per_window.png)

**Divergent windows.** A window counts as divergent if its component RMSE
exceeds 0.1 m/s at any horizon. That is above the worst error of persistence or
linear in any window of either setting (0.089 m/s), so it marks a model that has
run away rather than a hard window. Component RMSE, m/s:

| setting | window (case, start frame) | large model | small model, same window | true persistence |
|---|---|---|---|---|
| 60→20 | 926 (10p4, 804) | 0.023 at h9 → 0.057 at h10 → **0.284** at h20 | 0.018 at h20 | 0.052 at h20 |
| 1→79 | 769 (11p4, 539) | 0.045 at h50 → 0.209 at h60 → **0.598** at h79 | 0.018 at h79 | 0.036 at h79 |
| 1→79 | 594 (11p4, 84) | 0.036 at h60 → 0.060 at h70 → **0.278** at h79 | 0.021 at h79 | 0.041 at h79 |

- **Large: 3 divergent windows in 2,000 window-rollouts. Small: none.**
- These few windows dominate the large model's long-horizon averages: 56% of
  its squared error at h20 (60→20) and at h79 (1→79). They are why its h79
  error (4.81e-2) is about the same as persistence (4.91e-2), and why the
  intervals widen late.
- They are kept in the headline numbers because they are a real robustness
  difference. The "without divergent" column removes them (from both models,
  pairwise) to show the typical window.

**Reading.**
- **The large cube wins only the first step**: by 8% (60→20) and 6% (1→79) at
  h1, with intervals excluding 1. This matches its 4× more accurate codec and
  its lower teacher-forced error. By h2 the two are level.
- **From h5 on, the small cube is better in the typical window too.** In 1→79,
  the ratio without divergent windows grows steadily: 1.03 at h5, 1.04 at h20,
  1.06 at h40, 1.08 at h60, 1.12 at h79. Per window (fig7), the large model is
  worse in 59–61% of windows, with a median ratio of 1.05.
- **The large model is less stable when run free.** Three windows run away
  (to 5.5–17× persistence), two of them in case 11p4, the case where every
  method's worst windows sit, and in 1→79 only after h50. The small model never does, in any window or
  setting.
- **Both are still far ahead of the baselines and of v1.** The Large 5×5×5 (retrained)
  beats its own linear baseline free-running by 27% at h20 (60→20) and by 35%
  at h79 (1→79) once its divergent windows are removed. With them included it
  only matches persistence at h79. It beats v1 as published by 10× at h1 with
  the same 5×5×5 input and 47 latents.

**What it means.**
- **v1's published numbers were mostly the training setup.** The same input,
  retrained with the delta target and normalized inputs on a Mac budget, is 10×
  better at h1 and 1.6× at h20.
- **The larger input does not buy free-running accuracy at this budget.** It
  buys a slightly better first step, then drifts faster and occasionally
  diverges. The 3×3×3 is better beyond about 5 frames, more stable, and needs a
  quarter of the input. That supports the cheaper input and motivates the
  centroid-only size.
- **Caveats.** The large model was still improving at epoch 50, so some of the
  gap may close with more budget. The divergence count is small (3), so its rate
  is uncertain, although the contrast with zero for the small model is clear.
  The comparison combines input size and codec (47 v1 latents against 10
  small-cube latents); separating them would need a 5×5×5 encoder with 10
  latents.

## Third size: the singleton (2026-12-14)

The centre-only singleton (`transformer_singleton/`), trained with exactly these
settings, reaches teacher-forced final-frame L2 1.281e-3 m/s: 0.69× its linear
baseline, level with the Large 5×5×5 (retrained) (1.299e-3) and 38% below run 3
(2.073e-3). Run 3's encoder ceiling (1.795e-3) is above the singleton's total
error, so the small cube is limited by its 10-latent codec rather than by its
neighbourhood. Free-running, that lead does not carry over: on the same 1,000
windows the singleton is 0.95× run 3 at h1 but 1.02–1.09× at h5–h20, and 0.98×
at 1→79 h79; it never diverges. Details and figures (figS1–figS5):
`transformer_singleton/README.md`.

## Is the transformer worth it over a linear model?

> **Update 2026-12-13: answered, yes.** Free-running, the linear model falls to
> persistence and the transformer roughly halves its error from h≈10 on (see
> "Free-running rollouts" above). The discussion below, written before the
> rollouts, is kept as the reasoning behind the test.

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

- A teacher-forced one-step baseline for v1 on the same validation windows.
- Re-score the best checkpoint on all 2,000 validation windows with a
  per-window paired bootstrap interval on the gain over each baseline.
- A small MLP on the linear baseline's inputs, and optionally DMD on the latent
  sequences (see "Is the transformer worth it over a linear model?").
