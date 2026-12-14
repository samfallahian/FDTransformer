# FDTransformer

FDTransformer is a physics-modeling pipeline for turning original flow simulation
data into cube features, compressing those cubes with an autoencoder, learning
latent spatio-temporal dynamics with a transformer, and recovering/interpreting/predicting
physics.

The repository is organized as restartable stages. Each major folder has its own
README with detailed command-line options; this file is the clean project map.

## Repository Map

| Path | Role |
| --- | --- |
| `og_data_prep/` | Preprocesses original pandas `.pkl.gz` simulation files into corrected, scaled, cubed, and latent-enriched datasets. See `og_data_prep/README.md`. |
| `encoder/autoencoderGEN3/` | Trains and validates the GEN3 autoencoder that compresses 375 velocity cube features into 47 latent features. See `encoder/autoencoderGEN3/README.md`. |
| `transformer/` | Builds transformer HDF5 datasets, trains `OrderedTransformerV1`, evaluates decoded predictions, and draws metrics/robustness plots. See `transformer/README.md`. |
| `encoder_smaller_cube/` | **v2, small size (in progress):** 3×3×3 cube (81 values) → 10-latent encoder: dataset builder, trainer (warm start, LR schedules), v1-vs-v2 comparison. See `encoder_smaller_cube/README.md`. |
| `transformer_smaller_cube/` | **v2, small size (training ready):** latent field builder, v1-window recovery, `OrderedTransformerV1` trainer on small-cube latents. See `transformer_smaller_cube/README.md`. |
| `transformer_singleton/` | **v2, singleton (centre-only) size (trained and rolled out):** transformer on the centre velocity (u, v, w) of each grid point, no encoder. Identity decoder + field builder; reuses `transformer_smaller_cube/train.py` and `rollout.py` unchanged. See `transformer_singleton/README.md`. |
| `pySINDy/` | Prepares raw, encoded, and predicted fields for SINDy physics recovery and runs recovery/evaluation experiments. See `pySINDy/README.md`. |
| `helpers/` | Shared data loading, latent conversion, validation, and utility code used by the preprocessing and modeling stages. |
| `configs/` | Shared project metadata. Pipeline path configuration now lives in each stage's JSON config file. |
| `main.py` | Project-level runner for the transformer pipeline. |

## Setup

Create an environment and install the project dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

For CUDA machines, install the PyTorch build that matches your CUDA runtime if
the default `torch` package does not provide GPU support. The training and
evaluation scripts choose CUDA first, then Apple MPS, then CPU when `device` is
set to `auto`.

### Tests

```bash
PYTHONDONTWRITEBYTECODE=1 .venv-og-validation/bin/python -m pytest -q unit_tests
```

The suite takes about 40 s. The existing-data checks (`test_og_data_prep_output.py`,
`test_og_cube_integrity.py`) always check file coverage (all 12,000 frames present
and correctly named) in full. They read file *contents* from a seeded sample of 30
files that includes each case's first and last frame. Set `OG_DATA_FULL=1` to read
every file (~500 GB, slow; for audits after regenerating data), `OG_DATA_SAMPLE=N`
for a larger sample, or `OG_DATA_SEED` for a different one.
`test_transformer_data.py` needs the v1 HDF5 files (`TRANSFORMER_*_H5`) and fails
without them.

## Configuration

Each pipeline area uses a local JSON config:

| Area | Example config | Local config to create |
| --- | --- | --- |
| OG data prep | `og_data_prep/pipeline_config.json` | Edit directly or copy per machine. |
| Autoencoder | `encoder/autoencoderGEN3/config.example.json` | `encoder/autoencoderGEN3/config.json` |
| Transformer | `transformer/config.example.json` | `transformer/transformer_config.json` |
| pySINDy | `pySINDy/config.example.json` | `pySINDy/config.json` |

Host-specific paths should be kept in those JSON files or passed with CLI
overrides. The old host-keyed preferences file has been removed.

## Downloadable Data

Ready-made transformer datasets are available on Google Drive:

| File | Use | Suggested config key |
| --- | --- | --- |
| [`training_data.h5`](https://www.kaggle.com/datasets/lfmpaper/training-dataset-training-data-h5) | Transformer training HDF5. | `paths.training_h5` |
| [`validation_data.h5`](https://www.kaggle.com/datasets/lfmpaper/validation-data-validation-data-h5) | Transformer validation HDF5. | `paths.validation_h5` |
| [`evaluation_data.h5`](https://www.kaggle.com/datasets/lfmpaper/evaluation-dataset-evaluation-data-h5) | Prepared transformer evaluation HDF5 with original velocity metadata. | `paths.evaluation_h5` |
| [`Original-data.zip`](https://www.kaggle.com/datasets/lfmpaper/original-data-for-evaluation) | Original evaluation source data. Includes one `7.452e-02` m/s flow-speed case for evaluation. | `paths.evaluation_input_root` after extraction |

After downloading, place the HDF5 files wherever your local
`transformer/transformer_config.json` points, or update the matching `paths.*`
entries. Extract `Original-data.zip` before using it as `evaluation_input_root`.

## Typical Workflow

1. Run `og_data_prep/` stages to produce corrected/scaled cube files and
   latent-enriched `.pkl.gz` files.
2. Train or validate the GEN3 autoencoder in `encoder/autoencoderGEN3/`.
3. Build transformer HDF5 files, train the transformer, and evaluate it.
4. Use `pySINDy/` to compare raw, encoded, and transformer-predicted physics.

## Transformer Runner

The root `main.py` provides a clean way to run transformer stages from the
repository root:

```bash
python main.py transformer --list
python main.py transformer data --config transformer/transformer_config.json
python main.py transformer train --config transformer/transformer_config.json
python main.py transformer eval --config transformer/transformer_config.json
python main.py transformer all --config transformer/transformer_config.json
```

Available transformer steps are:

```text
prepare-data  validate-data  train  prepare-eval  evaluate  plots  corruption
```

Useful groups are:

```text
data = prepare-data + validate-data
eval = prepare-eval + evaluate + plots
all  = every transformer stage in order
```

For a small smoke-test dataset:

```bash
python main.py transformer data --config transformer/transformer_config.json --test-run
```

Common overrides are forwarded to the stages that support them:

```bash
python main.py transformer train evaluate \
  --config transformer/transformer_config.json \
  --device auto \
  --batch-size 8 \
  --limit-samples 1000
```

Preview commands without running them:

```bash
python main.py transformer all --config transformer/transformer_config.json --dry-run
```

For detailed per-stage options, run the stage script directly with `--help` or
see `transformer/README.md`.

## Requirements

`requirements.txt` lists the direct runtime packages used by the project:
PyTorch, NumPy/Pandas/SciPy, HDF5 support, plotting/reporting utilities, WandB,
and PySINDy/scikit-learn for physics recovery. It intentionally avoids storing a
full environment freeze so transitive dependencies can resolve cleanly for each
platform.

## Version 2 (in progress): three input sizes for learning the wake

**Why.** v1 (5×5×5 cube → 47-latent encoder → `OrderedTransformerV1`) only
modestly beats persistence. At horizon 79 (one context frame) its global centroid
L2 is 0.0397 m/s against 0.0452 m/s for persistence, about 12% lower. With 60
context frames it is *worse* than persistence: 0.0388 against 0.0043 m/s at
horizon 1, and 0.0324 against 0.0302 m/s at horizon 20. The autoencoder's
reconstruction error (~0.0005 m/s) is about 80× smaller, so the shortfall is in
the learned dynamics, not the compression. v2 asks whether a smaller, more local
input does **better or worse, and learns faster or slower**, than v1. The results
are intended for the publication.

### The three sizes

The same wake data is shown to the transformer at three neighbourhood sizes
around each centroid:

| Size | Neighbourhood | Values per centroid | Representation per token | Encoder | Transformer | Status |
| --- | --- | ---: | --- | --- | --- | --- |
| **Large** (v1 published; Large 5×5×5 (retrained)) | 5×5×5, radius 2 | 375 | 47 latents (7.98×) | `encoder/autoencoderGEN3/` | `transformer/` (v1); retrained in `transformer_smaller_cube/` | v1 baseline results below; retrained: trained and rolled out |
| **Small** (v2a) | 3×3×3, radius 1 | 81 | 10 latents (8.1×) | `encoder_smaller_cube/` | `transformer_smaller_cube/` | encoder tuned (centre L2 1.76e-3 m/s); transformer data verified, training ready |
| **Singleton / centroid only** (v2b) | 1×1×1, the point itself | 3 | vx, vy, vz (no compression; standardised by `--normalize`) | none (identity) | `transformer_singleton/` | done: teacher-forced 1.281e-3 m/s (0.69× linear); free-running within ~10% of small, no divergence |

**Naming used throughout the v2 documentation and figures.** The 5×5×5 size
appears in two forms, and they are not the same model:

| Name | What it is | Training |
| --- | --- | --- |
| **v1 (published)** | the original 5×5×5 transformer (`transformer/`), the published numbers | v1 protocol: raw-scaled tokens, absolute objective, 100 epochs × 250,000 windows on CUDA, effective batch 2051 |
| **Large 5×5×5 (retrained)** | the same stored v1 47-latent inputs, retrained through the v2 pipeline (`transformer_smaller_cube/runs/large_latent47_delta_norm_e50x4000`) | exactly the small cube's run 3 settings: `--predict-delta --normalize`, 50 epochs × 4,000 windows on MPS, effective batch 32 |
| Small 3×3×3 | v2 encoder, 10 latents | same as Large 5×5×5 (retrained) |
| Singleton | centre velocity only, identity codec | same as Large 5×5×5 (retrained) |

v1 had about 60× more training windows than the v2 runs, so comparing small
against v1 directly mixes input size with training budget. The Large 5×5×5
(retrained) removes the budget difference, so the size comparison (singleton vs
small vs large) is between models trained identically. Earlier commits called
this model the "large control"; run and rollout directory names keep `large_`.

Each token also carries the same 5 metadata features: x, y, z, relative time and
parameter. Token width is therefore 52 (large), 15 (small) or 8 (centroid only).
x-positions and cube points are both 4 grid units apart. A radius-2 cube shares
4 of its 5 x-planes with the next token's cube; a radius-1 cube shares 2 of 3.
Smaller sizes therefore repeat less of what neighbouring tokens already hold.

### Teacher-forced result, all three sizes (2026-12-14)

Same settings, same 400 validation windows and truth; final frame, m/s.

| | Singleton | Small 3×3×3 | Large 5×5×5 (retrained) |
| --- | ---: | ---: | ---: |
| transformer L2 / RMSE / MAE | **1.281e-3** / 7.40e-4 / 4.25e-4 | 2.073e-3 / 1.197e-3 / 7.76e-4 | 1.299e-3 / 7.50e-4 / 4.33e-4 |
| own linear baseline L2 | 1.855e-3 | 2.096e-3 | 1.064e-3 |
| transformer ÷ own linear | **0.69** | 0.99 | 1.22 |
| codec ceiling L2 | 0 | 1.795e-3 | 4.62e-4 |
| gain over true persistence (4.224e-3) | 69.7% | 50.9% | 69.2% |

The cheapest input (3 numbers, no encoder) is as accurate as the 5×5×5 one-step
ahead and clearly beats the 3×3×3, whose encoder error alone exceeds the
singleton's total error. Figure:
`transformer_singleton/figures/figS1_training_three_sizes.png`.

### Free-running result, all three sizes (2026-12-14)

Global centroid L2 (×10⁻³ m/s) on the same 1,000 v1 evaluation windows.

| setting, horizon | Singleton | Small 3×3×3 | Large 5×5×5 (retrained) | true persistence | v1 (published) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 60→20, h1 | 3.90 | 4.11 | **3.77** | 4.24 | 38.84 |
| 60→20, h20 | 14.00 | **12.99** | 20.73 (13.71 without 1 divergent window) | 30.16 | 32.43 |
| 1→79, h1 | 4.23 | 4.30 | **4.06** | 4.23 | — |
| 1→79, h79 | **27.93** | 28.49 | 48.09 (31.81 without 2 divergent windows) | 49.11 | — |
| divergent windows (of 2,000) | 0 | 0 | 3 | — | — |

Free-running, the three sizes stay within about 10% of each other in typical
windows, and all beat persistence about 2× at long horizons. The singleton's
teacher-forced lead over the small cube does not carry over: it is better at
h1 and h79 but 2–9% worse at h5–h20 (paired intervals exclude 1). The codec floor
matters one step ahead; over a rollout the dynamics dominate. The clearest size
effect is stability: only the large diverges. One seed per size, so few-percent
differences need repeated seeds. Figures: `transformer_singleton/figures/`
`figS2_rollouts_three_sizes.png`, `figS3_paired_ratios.png`, `figS4_per_window.png`,
`figS5_headline.png`.

### What is held fixed

Across all three sizes:

- the 80-frame × 26-x-position token layout (2,080 tokens per window);
- the same source windows (source case, start frame, y/z line);
- the transformer architecture (only the input/output width changes), the optimiser and the training budget;
- the evaluation windows (seed 42), both rollout settings (60→20 and 1→79), and the persistence baseline;
- scoring against physical centroid velocities in m/s, with the project's
  existing error definitions: global (RMS) L2, mean L2, component RMSE and
  component MAE (`performance_experiments/autoencoder_baseline.errors`);
- compression ratio where an encoder is used (~8×).

### What the paper reports for each size

- forecast error by horizon, and the gap to persistence;
- reconstruction ceiling: the encoder's centre-point error (large, small) or none (centroid only);
- training cost: wall time, steps to reach v1's best validation loss, parameter count, and memory per token;
- encoder reconstruction error for large vs small on the **same** centroids, in m/s.

### How the sizes are judged

**Persistence first, v1 second.** Persistence (repeat the last observed frame)
needs no training, so beating it is a test that the compute budget cannot
confound. Comparisons with v1 itself are confounded until all sizes share a
training budget (see the budget caveat in step 4). Working view (2026-12-12):
if the small cube cannot beat the large cube, shrinking further is unlikely to
help. The centroid-only size will still be run, for completeness and for the
reason in point 3 below.

**Two persistence baselines (adopted 2026-12-12).** Every latent-space model
decodes its prediction through the encoder, so it carries the codec's
reconstruction error whatever it learns. Each size is therefore scored against
both baselines:

| Baseline | Prediction | What beating it shows |
| --- | --- | --- |
| **Latent persistence** (headline) | decoded latent of the same x, previous frame | the transformer adds skill beyond copying, with the codec error held equal on both sides |
| **True persistence** | true velocity of the same x, previous frame | the whole system (codec + transformer) beats the no-skill forecast in physical terms |
| **Linear** (least squares in latent space) | last 3 same-x changes + the x-1 neighbour's current-frame change | the transformer beats a model a reviewer would try first; the real bar |

Latent persistence isolates the transformer's contribution without counting the
known encoder loss against it. True persistence keeps the physical claim honest.
For centroid-only (no codec) the two coincide. On the 400 small-cube validation
windows, at one step on the final frame, latent persistence is 4.389e-3 m/s and
true persistence 4.224e-3 m/s, only 3.9% apart.

Analysis that shapes the experiments:

1. **The encoder floor uses up some of the room for beating persistence, but
   only at short horizons.** Errors add roughly in quadrature. One-step
   persistence is 4.3e-3 m/s:
   - small cube: with a 1.76e-3 floor, the learned dynamics must be within
     √(4.3² − 1.76²) ≈ **3.9e-3** to win;
   - v1: with a 0.44e-3 floor, it has ≈ 4.28e-3.

   That is about 9% less room at horizon 1. At horizons 20–79, forecast errors
   are 3–4e-2 m/s and the floor contributes under 1%. The 4× encoder gap
   cannot decide the long-horizon result.
   *Measured since:* the quadrature estimate is pessimistic. Decoded latent
   persistence is only 3.9% worse than true persistence, not the ~18% that
   independent errors would give, because the codec error is strongly
   correlated between consecutive frames.
2. **Teacher-forced vs free-running separates representation from rollout.**
   With 60 true context frames, v1's free-running rollout scored 0.0388 m/s
   at horizon 1, 9× worse than persistence. For a one-step forecast, that
   points to errors compounding while the model generates the 26 tokens of a
   frame from its own guesses, not to poorly learned dynamics. The small-cube
   trainer logs **teacher-forced** one-step error against persistence every
   epoch:
   - beats persistence teacher-forced but not free-running → the rollout
     scheme is the problem, for every size;
   - cannot beat it even teacher-forced → the representation or the training
     budget is the problem.

   The same teacher-forced check should be run on v1 as a baseline (planned).
3. **Centroid-only is not just "less information".** v1 and the small cube
   train on error in latent space, which is not the same as the scored
   centre-velocity error. Centroid-only trains directly on (normalised)
   velocity and has no encoder floor, so it may not follow the large → small
   trend.

**Early check during training:** watch the final-frame line each epoch. The
transformer's L2 is green once it falls below latent persistence (~4.39e-3 m/s);
the true-persistence figure (~4.22e-3 m/s) turns green separately. The summary
line gives the percentage gain over latent persistence.

**Objective finding (2026-12-12).** With the absolute objective (v1's: predict
the next latent directly), the small cube was still **8× worse than
persistence** after 11 epochs (3.35e-2 vs 4.22e-3 m/s, teacher-forced), the
same ~9× gap as v1's h=1 rollout. The model has to learn to copy the previous
frame through 6 layers before it can add dynamics. With `--predict-delta`, the
model outputs a change added to the same-x previous-frame latent and the head
starts at zero, so training starts exactly at latent persistence.

**Scaling finding (2026-12-12).** The delta run still learned nothing (−0.25%
vs latent persistence after 750 steps, train loss flat), yet a least-squares
linear model reaches 2.10e-3 m/s, 52% better than latent persistence. The signal
exists. The raw tokens hide it: latents (std ~0.05, changes ~0.006) sit next to
raw metadata (x std 29, rel_time std 23), which also repeats the model's own
position/time embeddings. v1 builds its tokens the same way. With `--normalize`
(standardised inputs, output in units of the typical change), the model beats
latent persistence by 4.6%, and true persistence too, after 75 steps.
Caveat: much of the linear model's gain uses the x-1 neighbour in the current
frame, which is true data only under teacher forcing. History alone gains ~6%,
so free-running results will be harder.

### Roadmap

1. ✅ Build the small-cube dataset (100k train + 100k validation, frame-file-disjoint).
2. ✅ Train a first small-cube encoder and compare it with v1 on the same centroids.
3. ✅ Tune the small-cube encoder: the warm-started run (`runs/latent10_seed42_ft1`)
   halves the centre error and beats PCA-10.
   ✅ Confirmed against v1 on the same centroids: 4.0× at the centre, 6.7× over 27 points.
4. ⏳ Small-cube transformer (`transformer_smaller_cube/`). ✅ Latent field built
   (12,000 frames, 11.5 min). ✅ All 250,000 v1 training windows and 2,000
   validation windows recovered and verified. ✅ Trainer ready (v1 model class,
   unmodified). ✅ Run 1, absolute objective (`runs/small_latent10_e50x4000`):
   stopped after 11 epochs, still 8× worse than persistence. ✅ `--predict-delta`
   objective and latent-persistence baseline added. ✅ Run 2, delta objective,
   warm-started from run 1: stopped after 6 epochs, no learning (input scaling).
   ✅ `--normalize` and a logged linear baseline added; smoke check beats both
   persistence baselines after 75 steps. ✅ Run 3, delta + normalized, from
   scratch (`runs/small_latent10_delta_norm_e50x4000`, 50 epochs, 8.3 h):
   teacher-forced 2.073e-3 m/s, 53% below latent persistence and level with
   linear. ✅ Free-running rollouts on v1's exact evaluation windows
   (`transformer_smaller_cube/rollout.py`): the transformer beats linear and both
   persistence baselines at every horizon after the first, ~57% below linear at
   h=20, and is 2.5–9× below v1.

   ![Small-cube free-running forecast error after 60 observed frames](transformer_smaller_cube/figures/fig2_rollout_60to20.png)
   **Budget caveat:** v1 used effective batch 2,051 over 100 epochs × 250k
   windows on CUDA (~25M window passes). This Mac manages ~6 windows/s, so local
   runs are reduced-budget. A fair paper comparison needs the large size
   re-trained at the same budget, or the small size run on CUDA with v1's
   protocol.
5. ☐ Teacher-forced one-step baseline for v1 (large) on the same validation
   windows, against both persistence baselines. This tells representation and
   rollout problems apart (point 2 above).
6. ⏳ Large 5×5×5 (retrained) model trained at the same reduced budget as the small
   cube, with the same delta objective and normalized scaling, so neither is
   confounded with the input size (v1's published numbers use raw scaling and the
   absolute objective). ✅ Tooling: `build_latent_field.py --latent-source stored`
   builds a 47-latent field from v1's stored latents on the same grid, with
   identical truth and windows. Smoke check: 6.3 windows/s, learning after 14 steps.
   ✅ Built and trained (8 h 26 min, the same settings as small run 3).
   Teacher-forced final-frame L2 1.299e-3 m/s (small: 2.073e-3), +69.4% over
   latent persistence, but 1.22× its own linear baseline (1.064e-3), which v1's
   4× more accurate codec makes much stronger. Still improving at epoch 50.
   ✅ Free-running rollouts on v1's windows: 60→20 (n=1000), 1→79 (n=100 and
   n=1000), compared pairwise with the small cube on the same windows. The large
   cube wins the first step (ratio 0.92–0.94 at h1). From h5 the small cube is
   better in the typical window (1→79: 1.03 at h5 rising to 1.12 at h79, with
   divergent windows removed), and the large model is worse in about 60% of
   windows. The large model also **diverges in 3 of 2,000 window-rollouts**
   (component RMSE up to 0.6 m/s; the small model never does), which takes its
   1→79 h79 error up to persistence level (ratio 1.69 with them).
   It still beats v1 as published by 10× at h1. Conclusions: v1's published
   numbers were mostly its training setup, and the larger input does not
   improve free-running accuracy or stability at this budget.
   Figures: `transformer_smaller_cube/figures/fig6_small_vs_large.png` and
   `fig7_per_window.png`; details in `transformer_smaller_cube/README.md`
   ("Large 5×5×5 (retrained): free-running rollouts").
7. ✅ Singleton / centroid-only (`transformer_singleton/`). ✅ Tooling: an identity
   decoder and `build_field.py`, which hard-links the small-cube field's centre
   velocities as the "latents" (about 7 s, no new data pass, no extra disk). The
   small cube's `train.py` and `rollout.py` then run unchanged, with the same
   windows, settings and metrics as the other two sizes. Smoke checks: truth
   bit-identical to the small and large fields; latent persistence == true
   persistence; ceiling 0; 6.9 windows/s; learning after 14 steps. ✅ Field
   built. ✅ Trained (8 h 03 min, run 3's settings). Teacher-forced final-frame
   L2 **1.281e-3 m/s** (RMSE 7.40e-4, MAE 4.25e-4), +69.7% over persistence and
   **0.69× its own linear baseline** (1.855e-3); below linear from epoch 10. It
   equals the Large 5×5×5 (retrained) (1.299e-3) and is 38% better than the
   small cube (2.073e-3), whose 10-latent codec alone loses 1.795e-3. Still
   improving at epoch 50. Figure:
   `transformer_singleton/figures/figS1_training_three_sizes.png`.
   ✅ Free-running rollouts (60→20 n1000, 1→79 n100 and n1000) on v1's windows.
   The teacher-forced lead does not carry over: singleton ÷ small is 0.95 at h1,
   1.02–1.09 at h5–h20 (intervals exclude 1) and 0.98 at h79 (1→79). Against the
   large it is 2–5% worse to h20 in typical windows and 12% better at h79.
   No divergent windows in 2,000 (small 0, large 3). It beats v1 (published) by
   1.5–10× on the same windows. Figures `transformer_singleton/figures/figS2`–`figS5`;
   details in `transformer_singleton/README.md`.
8. ☐ Write up the three-way comparison: accuracy against persistence (teacher-
   forced and free-running), accuracy against v1 at equal budget, the codec-floor
   argument (small is limited by its encoder, not its neighbourhood), and
   training cost.
9. ☐ Publication robustness (to decide): repeat seeds per size; re-score
   teacher-forced on all 2,000 validation windows with a paired bootstrap; a
   longer singleton run, since it was still improving at epoch 50.

### Results so far: small-cube encoder (2026-12-12)

The dataset has 100,000 training and 100,000 validation 3×3×3 cubes from
`Final_Cubed_OG_Data_wLatent` (seed 42). Each split uses 1,000 frame files, no
frame file appears in both, and all 10 flow speeds are present in each.
Validation therefore tests new frames, not new flow conditions.

Below, both encoders are scored on the same 100,000 validation centroids, in m/s
(`encoder_smaller_cube/comparisons/latent10_seed42/summary.json`):

| Centre-point metric | Large 5×5×5 → 47 | Small 3×3×3 → 10 (first run) | Small / large |
| --- | ---: | ---: | ---: |
| `global_centroid_l2` (RMS L2) | 4.360e-04 | 3.346e-03 | 7.7 |
| `mean_centroid_l2` (mean L2) | 3.453e-04 | 2.874e-03 | 8.3 |
| `component_rmse` | 2.517e-04 | 1.932e-03 | 7.7 |
| `component_mae` (absolute) | 1.720e-04 | 1.400e-03 | 8.1 |

Over all 27 inner points, the small encoder is about 22–24× worse. v1 may have
seen these frames in training; v2 has not. Even so, the first small encoder's
error is about 10× below the v1 transformer's forecast error.

PCA with 10 components beat this first run by 3× (scaled-unit RMSE 4.29e-3 vs
1.40e-2), so the network was optimisation-limited, not capacity-limited.

**Warm-started run (`runs/latent10_seed42_ft1`).** This run starts from the
first run's weights and uses lr 1e-3 with a cosine schedule, batch 256, no
dropout and 300 epochs (18.2 min on MPS, converged). Validation, in m/s:

| | `global_centroid_l2` | `mean_centroid_l2` | `component_rmse` | `component_mae` |
| --- | ---: | ---: | ---: | ---: |
| Centre | 1.761e-03 | 1.361e-03 | 1.017e-03 | 6.737e-04 |
| 27 inner points | 3.132e-03 | 2.290e-03 | 1.808e-03 | 1.135e-03 |

The centre error is 47% lower than the first run, and the 27-point error is 72%
lower. The scaled RMSE over 81 values (3.92e-3) now beats PCA-10, and train and
validation errors are nearly equal, so there is no overfitting. 

**Confirmed comparison with v1** (`encoder_smaller_cube/comparisons/latent10_seed42_ft1`,
same 100,000 centroids, centre against physical originals, m/s):

| Metric | v1 5×5×5 → 47 | v2 3×3×3 → 10 | v2 / v1 (first run) |
| --- | ---: | ---: | ---: |
| Centre global L2 | 4.360e-04 | 1.761e-03 | **4.0** (7.7) |
| Centre mean L2 | 3.453e-04 | 1.361e-03 | **3.9** (8.3) |
| Centre RMSE | 2.517e-04 | 1.017e-03 | **4.0** (7.7) |
| Centre MAE | 1.720e-04 | 6.737e-04 | **3.9** (8.1) |
| 27-point global L2 | 4.683e-04 | 3.132e-03 | **6.7** (23.8) |

Interpretation: v1 still reconstructs 4× better at the centre, with a v1-favoured
setup (possible training overlap, 20× more training rows). The small encoder's
centre error is about 20× below the v1 transformer's forecast error (~3–4e-2
m/s), so the reconstruction ceiling will not limit a small-cube transformer. The
small cube concentrates its accuracy at the centre: its centre error is 1.8×
lower than its 27-point error, while v1's is nearly uniform. This is good enough
to move on to step 4. Full tables, interpretation and commands are in
`encoder_smaller_cube/README.md`.

## Version Notes

### 2026-12-14 — Singleton free-running rollouts; three-size figures

- Rollouts committed: `transformer_singleton/rollouts/singleton_delta_norm_e50_`
  `{ctx60_h20_n1000, ctx1_h79_n100, ctx1_h79_n1000}` (v1 windows identical;
  ceiling ~1.3e-8 from float32 unit conversion, as expected).
- Paired with small and large on identical windows: singleton ÷ small 0.949
  [0.939, 0.960] at 60→20 h1, 1.078 [1.058, 1.097] at h20; 1→79: 1.094 at h20,
  0.980 [0.965, 0.997] at h79. Singleton ÷ large (divergent removed) 1.02–1.05
  to h20, 0.878 at h79. No singleton divergences (large: 3 of 2,000).
- Singleton vs v1 (published) on the same windows: 9.9× better at 60→20 h1,
  2.3× at h20; 1.5× at 1→79 h79 (100 windows).
- `transformer_singleton/plot_results.py` extended: figS2 (error vs horizon, all
  sizes, bands), figS3 (paired ratios), figS4 (per-window scatter vs small and
  large), figS5 (headline bars); paired statistics printed to the console.
- Docs: free-running tables in the v2 section and the singleton README,
  roadmap 7 complete, reading and caveats (one seed per size).

### 2026-12-14 — Singleton trained: beats its linear baseline, equals the large

- `transformer_singleton/runs/singleton_centre3_delta_norm_e50x4000` committed
  (best.pt, history.csv, summary.json; last.pt git-ignored). 50 × 4,000
  windows, 8 h 03 min on MPS, 4,769,283 parameters, best epoch 50.
- Teacher-forced final frame: L2 1.281e-3 m/s, RMSE 7.40e-4, MAE 4.25e-4;
  persistence 4.224e-3 (+69.7%); own linear 1.855e-3 (0.69×, below it from
  epoch 10; all frames from epoch 7). Small 3×3×3: 2.073e-3 (0.99× linear).
  Large 5×5×5 (retrained): 1.299e-3 (1.22× linear).
- Reading: the singleton equals the large (1.4% apart, one seed, 400 windows)
  and is 38% better than the small, whose codec ceiling (1.795e-3) exceeds the
  singleton's whole error. The epoch-3 projection (~1.96e-3, just short of
  linear) was wrong; the singleton fell faster than small run 3.
- New `transformer_singleton/plot_results.py` →
  `figures/figS1_training_three_sizes.png/.pdf`: error per epoch, ratio to own
  linear, and the epoch-50 error budget per size.
- Docs: three-size teacher-forced table (above), roadmap 7 and 9, singleton
  README result section, rollout commands and plan.

### 2026-12-13 — Naming: "Large 5×5×5 (retrained)"; singleton training under way

- The retrained 5×5×5 model, previously called the "large control", is now
  **Large 5×5×5 (retrained)** in all documentation, figure labels, plot titles
  and console banners, to separate it clearly from **v1 (published)**. A naming
  table is in "The three sizes". No numbers changed. Figures fig1–fig7 and the
  three large rollout `horizon_metrics.png` plots were redrawn with the new
  label from their stored results (no retraining or re-rollout).
- Singleton field built (`field_centre3`) and training started. Early epochs,
  teacher-forced final-frame L2 in m/s: 3.823e-3, 3.326e-3, 2.887e-3 (epochs
  1–3), against persistence 4.224e-3 and linear 1.855e-3. The `train`/`val`
  numbers on the epoch line are squared errors (MSE, here in (m/s)², since the
  singleton's latents are velocities), so they look about three orders of
  magnitude smaller than the L2 lines; √8.39e-6 ≈ 2.9e-3 m/s is the same scale.
  The real gap to linear is 1.56× (final frame) and 1.24× (all frames). The
  comparison with the other sizes at the same epoch is in
  `transformer_singleton/README.md`.

### 2026-12-13 — Singleton (centre-only) size prepared: `transformer_singleton/`

- New directory `transformer_singleton/`, the third input size: the transformer
  sees only the centre velocity (u, v, w) of each grid point (token width 8),
  with no encoder.
- `identity_decoder.py` / `identity_decoder_scripted.pt`: a pass-through codec
  (`latent_dim` 3, `decode(x) = x`), so the shared training and rollout code
  needs no singleton-specific path.
- `build_field.py`: builds the singleton field by hard-linking the small-cube
  field's `centre.npy` (as latents and truth), `present.npy` and
  `v1_latent1.npy`. It checks that the decoder is an exact identity, that decoding
  reproduces the stored centre exactly, and (with `--verify-field`) that the
  truth is bit-identical to other fields. The existing v1 window indexes apply as
  they are.
- `transformer_smaller_cube/common.py`: `INPUT_SIZES` / `input_size()` name the
  size from the manifest (`input_size`, falling back to `latent_source` for older
  fields). `train.py` and `rollout.py` banners, rollout plot titles and
  `summary.json` (`input_size`) use it. Palette key `centroid` → `singleton`.
- Checks on real data: build 6.7 s (hard links), truth bit-identical to the large
  field, decoder check 0. Training smoke (7p8, 14 steps): 4.77M parameters,
  6.9 windows/s, latent persistence = true persistence = 4.451e-3, ceiling 0,
  +1.43% at step 14. Rollout smoke runs.
- Tests: `unit_tests/test_transformer_singleton.py` (6 new). Full suite 81
  passed, 3 pre-existing failures (`test_transformer_data.py`, need the v1 HDF5
  environment variables).

### 2026-12-13 — Large 5×5×5 (retrained): 1→79 at 1,000 windows, figures

- `rollouts/large_delta_norm_e50_ctx1_h79_n1000` (1,000 windows, 8 min). Paired
  with the small cube on the same windows, centroid L2 m/s: h1 4.06e-3 vs
  4.30e-3 (ratio 0.944 [0.933, 0.955], large better); h20 1.39e-2 vs 1.34e-2
  (1.043 [1.029, 1.056]); h79 4.81e-2 vs 2.85e-2 (1.688 [1.104, 2.447]; 1.117
  with divergent windows removed).
- Divergent window (component RMSE > 0.1 m/s at any horizon, above the worst
  persistence or linear error anywhere, 0.089): large model 3 of 2,000
  window-rollouts (926 in 60→20; 769 and 594 in 1→79, both case 11p4, after
  h50); small model none. They are 56% of the large model's final-horizon
  squared error in both settings.
- `plot_results.py`: new fig6_small_vs_large (both settings at n=1000, 95% bands,
  paired large ÷ small ratio, dotted curves with the divergent windows removed)
  and fig7_per_window (paired scatter of final-horizon error per window,
  divergent windows circled). fig5_headline gains the Large 5×5×5 (retrained). Input size
  is an ordinal one-hue blue ramp (small #257de0, large #0e3d7e, #84b9f3
  reserved for centroid-only; validated with --ordinal), so fig3 now separates
  its two settings by line style. Direct-label swatches show the line style.
- The draft fig6 script and image are removed (superseded).

### 2026-12-13 — Large 5×5×5 (retrained): free-running rollouts

- `rollouts/large_delta_norm_e50_ctx60_h20_n1000` and `..._ctx1_h79_n100`: same
  protocol, windows (identity with v1 verified) and settings as the small-cube
  rollouts.
- Paired comparison with the small cube on the same windows, centroid L2 m/s:
  h1 large better (60→20: 3.77e-3 vs 4.11e-3, ratio 0.92 [0.91, 0.93]); crossover
  near h5; small better beyond (1→79 h79: 2.50e-2 vs 2.80e-2, ratio 1.12
  [1.04, 1.22]).
- One large-model divergence in 60→20 (window 926, case 10p4, start 804) from h10,
  reaching 0.28 m/s at h20 (5.5× persistence), 58% of its h20 squared error.
  The h20 ratio is 1.60 [1.04, 2.36] with it and 1.05 without. No comparable
  failure for the small model (worst window 0.027 m/s).
- The Large 5×5×5 (retrained) beats its own linear baseline free-running (27% at h20,
  38% at h79) and v1 as published (10× at h1, 1.4× at h79).
- Draft figure `transformer_smaller_cube/figures/fig6_small_vs_large_draft.png`
  (script beside it): error vs horizon for both settings with bootstrap bands,
  v1 and true persistence, and the paired large ÷ small ratio.
- Pending: the 1→79 n=1000 rollout is complete but not yet reviewed or
  committed; then the centroid-only size (roadmap 7).

### 2026-12-13 — Large 5×5×5 (retrained) trained

- `runs/large_latent47_delta_norm_e50x4000`: 47 stored v1 latents, run 3's exact
  settings (`--predict-delta --normalize`, 50 × 4,000 windows, batch 8 × 4,
  lr 1e-4, MPS), 8 h 26 min, best epoch 50.
- Teacher-forced, final frame, m/s: transformer L2 1.299e-3 / RMSE 7.50e-4 /
  MAE 4.33e-4; latent persistence 4.246e-3; true persistence 4.224e-3; linear
  1.064e-3; ceiling 4.62e-4. +69.4% over latent persistence, 37% below the small
  cube in m/s, but behind its own linear baseline (ratio 1.22; small: 0.99).
- Still 2.8× above its codec ceiling (small: 1.16×) and still improving at the
  last epoch, so it is budget-limited.
- `rollout.py` announces the input size in a rainbow banner, labels its plot by
  size, and records `latent_source` and `centre_index` in `summary.json`.
  Smoke-checked on the large checkpoint (4 windows, 60→20 and 1→79).
- Next: free-running rollouts on v1's evaluation windows, then small-vs-large
  figures.

### 2026-12-13 — Large 5×5×5 (retrained) prepared

- `build_latent_field.py --latent-source stored`: builds the latent field from
  v1's stored `latent_1`–`latent_47` (no encoding); the manifest records
  `centre_index` (186 of 375 for v1, 39 of 81 for the small cube) and a decoder
  check (centre L2 5.8e-4 m/s on 7p8). Truth, presence and window keys are
  bit-identical to the small field, so the same window indexes serve both sizes.
- `train.py` and `rollout.py` read `centre_index` from the manifest, and
  training announces the input size in a rainbow banner.
- Smoke check (7p8 only): 4.79M params, 6.3 windows/s, +1.06% vs latent
  persistence at step 14. The large cube's teacher-forced linear baseline is
  1.12e-3 m/s (small: 2.10e-3), a stronger bar.
- Plan: train with run 3's exact settings (50 × 4,000 windows, ~8.3 h on MPS),
  then rollouts and small-vs-large figures.

### 2026-12-13 — Small cube: run 3 complete, free-running rollouts

- Run 3 (`--predict-delta --normalize`, from scratch, 50 epochs × 4,000
  windows, 8 h 18 min): teacher-forced final-frame L2 2.073e-3 m/s, +52.8% vs
  latent persistence. It levels off at the linear baseline (ratio 0.989,
  within noise) from epoch 35.
- `transformer_smaller_cube/rollout.py`: free-running evaluation on v1's
  evaluation windows (same `sample_indices`, verified identical), scored
  against the physical originals with v1's rollout metrics. Methods: transformer,
  free-running linear, latent and true persistence, ceiling; v1's curve
  alongside. Paired bootstrap 95% intervals; key/value-cached generation (4.2 min
  for 60→20 × 1,000 windows); leak test (future frames ×100 noise → identical output).
- 60→20, 1,000 windows, centroid L2: h=1 4.11e-3 (linear 4.39e-3, true persistence
  4.24e-3, v1 3.88e-2); h=20 1.30e-2 (linear 3.05e-2, true persistence 3.02e-2,
  v1 3.24e-2); ratio to linear 0.937 → 0.426, all intervals below 1.
- 1→79, v1's 100 windows: below every baseline from h=2 to h=79 (h=79 2.50e-2 vs
  persistence 4.52e-2, v1 3.97e-2). At h=1 true persistence is still lower
  (4.18e-3 vs 4.33e-3). On all 1,000 windows: ratio to linear 0.963 → 0.445 (h=20)
  → 0.581 (h=79), every 95% interval below 1; true persistence still wins at h=1 (1.6%).
- `transformer_smaller_cube/plot_results.py`: five figures (PNG + PDF) from the
  committed results: error vs horizon for both settings with 95% bands, ratio to
  linear, a headline bar chart at h=1/20, and training curves for runs 1–3.
  Embedded in `transformer_smaller_cube/README.md`.
- Free-running, the linear model collapses to latent persistence (its
  teacher-forced gain came from the true x-1 neighbour), and the transformer
  keeps its skill. That answers "is it worth it over linear" in its favour.
  The large-vs-small comparison with v1 is still confounded by v1's raw scaling
  and absolute objective; roadmap 6 retrains v1 with the same settings.

### 2026-12-12 — Normalized scaling and a linear baseline

- Test suite: the two existing-data scans now read a seeded, case-stratified
  sample of 30 files by default (`OG_DATA_FULL=1` for all). File coverage is
  still checked in full. The suite runs in ~40 s instead of timing out.
- Run 2 (delta, warm-started from run 1) stopped after 6 epochs: val latent MSE
  flat at 4.12e-5, gain vs latent persistence −0.30% to −0.03%. No learning.
- Diagnostic (least squares on the same windows): history + x-1 neighbour
  reaches 1.84e-3 m/s in true velocity and 2.10e-3 decoded from latent space,
  ~52–57% better than persistence. History alone gains only ~6%. Linear
  extrapolation in time is 19% worse than persistence.
- Cause: raw token scaling. Latents (std ~0.05, change ~0.006) sit next to raw x
  (std 29), rel_time (std 23), y, z and param. x and rel_time are redundant with
  the model's own embeddings.
- `train.py --normalize`: standardised token features, with the output expressed in
  units of the typical change (same-x frame-to-frame, or x-to-x for frame-0
  targets, or the latent std in absolute mode). Reported losses stay in latent
  units.
- Linear baseline (least squares; last 3 same-x changes + x-1 current-frame
  change) and reference stats fitted on 1,000 training windows at start-up,
  stored in checkpoints, and logged as a fourth validation reference with all
  four metrics.
- Smoke check, from scratch: +2.1% / +3.3% / +4.6% vs latent persistence after
  25 / 50 / 75 steps, and beats true persistence at step 75.

### 2026-12-12 — Delta objective and latent-persistence baseline

- Small-cube run 1 (absolute objective, v1's) stopped after 11 epochs: val latent
  MSE 1.43e-3; final-frame teacher-forced L2 3.35e-2 m/s against persistence's
  4.22e-3 m/s, 8× worse. That matches v1's 9× gap at h=1. Diagnosis: the absolute
  objective makes the model learn the identity copy before any dynamics.
- `transformer_smaller_cube/train.py --predict-delta`: prediction = same-x
  previous-frame latent (26 tokens back, causally visible) + model output. The
  head is zero-initialised, and zeroed again when warm-starting from an absolute
  checkpoint. Resuming with a mismatched objective, or warm-starting an absolute
  run from a delta checkpoint, is refused. At the start of run 2 the val latent
  MSE drops from 1.43e-3 to 4.11e-5.
- New headline baseline, **latent persistence** (decoded previous-frame latent),
  logged next to true persistence. It holds the codec error equal and isolates the
  transformer's contribution. Measured: 4.389e-3 vs true 4.224e-3 m/s (final frame).
- Run 1 committed (`best.pt`, history, summary). `last.pt` files under
  `transformer_smaller_cube/runs/` are ignored: they are resume-only and ~57 MB each.

### 2026-12-12 — Evaluation plan refined

- Adopted persistence as the primary yardstick, with v1 second because of the
  budget confound.
- Recorded three points that shape the experiments: the encoder floor matters
  only at short horizons (about 9% less room at h=1, under 1% at h≥20);
  teacher-forced vs free-running error separates representation from rollout
  (v1's h=1 rollout is 9× worse than persistence); centroid-only trains
  directly on velocity.
- Roadmap extended with a v1 teacher-forced baseline, an equal-budget v1
  retrain (now the Large 5×5×5 (retrained)), and a centroid-only build that reuses the latent field and window
  index.

### 2026-12-12 — Small-cube transformer pipeline

- `transformer_smaller_cube/build_latent_field.py`: encoded all 12,000 source
  frames on the transformer grid with the tuned small encoder (7.4 GB field,
  11.5 min, no missing lines; spot-checked against direct encoding).
- `transformer_smaller_cube/index_v1_windows.py`: recovered the source case,
  y/z line and start frame of **every** v1 training window (250,000/250,000)
  and of 2,000 validation windows, verified on all 80 frames. This gives the v1
  HDF5 files provenance they previously lacked.
- `transformer_smaller_cube/train.py`: v1's `OrderedTransformerV1` (unmodified,
  15-dim tokens). Teacher-forced validation in m/s against persistence and the
  reconstruction ceiling. Rainbow banners for scratch, warm start and resume;
  tqdm; resumable `last.pt`.
- Found v1's real training protocol in its checkpoint: effective batch 2,051,
  100 epochs × 250k windows, CUDA. MPS throughput (~6 windows/s) makes local
  runs reduced-budget.

### 2026-12-12 — Version 2 started: three input sizes

- Planned a three-size study: large 5×5×5 (v1), small 3×3×3, and centroid only.
  Added `encoder_smaller_cube/`, `transformer_smaller_cube/` (plan) and
  `transformer_centroid_only/` (plan). See "Version 2" above.
- Built the small-cube dataset: 100k + 100k rows, frame-file-disjoint, with
  per-row provenance in `manifest.json` and the `.npz` files.
- Added the small-cube AttentionSE encoder (81 → 10) and its training script.
  The script supports warm starts (`--init-from`), cosine or plateau LR
  schedules with warm-up, and on-device data with one host sync per epoch. It
  has tqdm progress bars, coloured logs, and rainbow banners that say whether a
  run is a warm start or from scratch.
- Error reporting now uses the project's four existing metrics (RMS L2, mean L2,
  component RMSE, component MAE, in m/s) at the centre and over all 27 inner
  points. The first run had recorded only scaled-unit RMSE.
- Added `compare_encoders.py` (large vs small encoder on the same centroids,
  provenance-checked). First result: the small encoder's centre-point error is
  7.7× v1's. Diagnosis: optimisation-limited, since PCA-10 beats it 3×. Warm-start
  probes chose lr 1e-3, batch 256, dropout 0 and cosine LR for the next run.
- Warm-started run `runs/latent10_seed42_ft1` (300 epochs, 18.2 min): centre
  global L2 1.761e-3 m/s (−47%), 27-point global L2 3.132e-3 m/s (−72%). Scaled
  RMSE 3.92e-3 beats PCA-10.
- Confirmed with `compare_encoders.py` on the same 100k centroids (centre
  against physical originals): v2/v1 = 4.0× at the centre (was 7.7×) and 6.7×
  over 27 points (was 23.8×). Reconstruction is about 20× below the v1 forecast
  error, so the next step is the small-cube transformer.

### 2026-12-11 — Longer physical-centroid rollout

- Extended the v1 rollout to configurable context lengths. The 100-window,
  seed-42 study used **one observed frame and 79 forecast frames**, the maximum
  within the existing 80-frame windows. It completed on MPS with batch size 1
  in 20:41 of rollout processing; peak memory was not measured. This differs
  from the earlier 60-frame-context study, so their horizons are not directly
  comparable as identical experiments. Sampled windows may overlap.
- Global centroid errors at horizon 79 (m/s; L2 is RMS vector error):

  | Method | L2 | RMSE | MAE |
  | --- | ---: | ---: | ---: |
  | Transformer | 0.039653 | 0.022894 | 0.016581 |
  | Persistence | 0.045209 | 0.026101 | 0.017404 |
  | Autoencoder | 0.000456 | 0.000263 | 0.000183 |

  All methods are scored against physical centroid velocities. Persistence
  repeats the decoded observed frame; the autoencoder decodes each target latent
  and is a reconstruction reference, not a forecast.
  [Aggregate curves](performance_experiments/v1_rollout_physical_79_100/horizon_metrics.png);
  600 dpi per-window whisker plots: [1–20](performance_experiments/v1_rollout_physical_79_100/whiskers_1_20.png),
  [21–40](performance_experiments/v1_rollout_physical_79_100/whiskers_21_40.png),
  [41–60](performance_experiments/v1_rollout_physical_79_100/whiskers_41_60.png),
  [61–79](performance_experiments/v1_rollout_physical_79_100/whiskers_61_79.png).
  Whisker plots use per-window metrics, logarithmic scales, 1.5 × IQR whiskers,
  and hide outliers; their mean vector L2 differs from global RMS vector L2.
  See `transformer/README.md` for reproduction commands and limitations.

### 2026-12-11 — Transformer evaluation and physical-centroid rollout

- Added source-provenance validation for transformer datasets and updated new
  evaluation files to retain physical centroid velocities at every frame.
  Older datasets lacking provenance cannot be independently source-verified.
- Added reproducible centroid-only autoencoder, one-step transformer and
  autoregressive rollout comparisons, with L2, RMSE and MAE results and figures.
- Completed the 1,000-window physical-centroid rollout on MPS with seed 42,
  60 context frames and horizons 1–20; 125 batches took 1:27:06. Results are
  in `performance_experiments/v1_rollout_physical_1000/`. Each horizon compares
  predictions to the corresponding physical original; persistence repeats the
  last observed decoded centroid and the autoencoder decodes the target latent.
  Global metrics at horizons 1 and 20 (m/s; L2 is RMS vector error):

  | Horizon | Method | L2 | RMSE | MAE |
  | --- | --- | ---: | ---: | ---: |
  | 1 | Transformer | 0.038841 | 0.022425 | 0.015043 |
  | 1 | Persistence | 0.004253 | 0.002456 | 0.001728 |
  | 1 | Autoencoder | 0.000483 | 0.000279 | 0.000190 |
  | 20 | Transformer | 0.032428 | 0.018722 | 0.013075 |
  | 20 | Persistence | 0.030154 | 0.017410 | 0.010103 |
  | 20 | Autoencoder | 0.000478 | 0.000276 | 0.000189 |

  [All-horizon aggregate figure](performance_experiments/v1_rollout_physical_1000/horizon_metrics.png).
  The box-and-whisker figure below compares the per-window distributions at
  horizons 1 and 20. Boxes show the interquartile range and median; whiskers
  extend to observations within 1.5 times that range, with outliers hidden.
  The logarithmic vertical scale makes the autoencoder errors visible. Its L2
  is the mean of centroid vector errors per window, not the global RMS vector
  error in the table; per-window RMSE values also differ from global RMSE.

  ![Centroid error distributions at horizons 1 and 20](performance_experiments/v1_rollout_physical_1000/endpoint_whiskers.png)

  [All 20 horizons: whisker distributions for 100 windows](performance_experiments/v1_rollout_physical_1000/all_horizons_whiskers_100.png).
  This uses the same 100 randomly selected windows at every horizon (seed 42)
  from the completed 1,000-window run; it does not run new forecasts. Boxes,
  whiskers, metrics, and reference velocities have the same meaning as above.
  Only horizons 1–20 are available in the saved results.

  Recreate it from the saved per-window CSV (use a new output filename):

  ```bash
  python performance_experiments/plot_rollout_whiskers.py performance_experiments/v1_rollout_physical_1000/per_sequence.csv endpoint_whiskers.png
  python performance_experiments/plot_rollout_whiskers.py performance_experiments/v1_rollout_physical_1000/per_sequence.csv all_horizons_whiskers_100.png --all-horizons --samples 100 --seed 42
  ```

  These are aggregate results on the sampled windows, which may overlap; they
  do not establish performance on independent unseen simulations. The run
  emitted a PyTorch `torch.jit.load` deprecation warning.

### 2026-12-10 — OG data validation and compression investigation

- Added read-only checks in `unit_tests/` for the expected cube and latent
  output schemas and time-step coverage, to help determine whether OG data prep
  needs to be rerun. Set the data root in `og_data_prep/pipeline_config.json`
  to `/Users/kkreth/PycharmProjects/data` and created `.venv-og-validation`
  with the pinned NumPy and pandas versions. All 12,000 existing latent files
  passed structural checks across ten cases and 1,200 time steps each; this
  alone does not establish numerical correctness.
- Updated cube creation to fail with `MISSING DATA FOR CUBE CREATION, check
  source velocity and positional data for consistency.` when a mapped neighbor
  is missing, rather than silently filling its velocities with zeros. Added
  tests for missing neighbors, legitimate zero velocities, and error propagation.
- Added source-based checks for historical zero padding and independent cube
  reconstruction. Generated four intermediate cube files; three seeded samples
  matched their source-derived cubes and existing latent values exactly, and
  passed the zero-padding checks. Nine focused tests passed. Subsequently, the
  exhaustive source-based zero-neighbor scan and latent structural scan both
  passed across all 12,000 files, taking approximately 95 and 96 minutes,
  respectively. These checks do not establish numerical correctness for every
  cube; independent reconstruction covered three samples. See
  `og_data_prep/README.md` for usage and limitations.
- Investigated generating all 12,000 intermediate files to enable broader
  comparison. An initial gzip-based estimate was about 412 GiB versus 386 GiB
  available, so full generation was not attempted. The intermediates are used
  to build autoencoder datasets and to produce latent-enriched outputs.
- Added `performance_experiments/` to benchmark lossless compression on three
  randomly selected files from the four available intermediates. All 18 codec
  round trips matched by SHA-256. Four-thread `zstd` level 6 averaged 0.187 s
  per file and projected about 166 GiB for 12,000 files, compared with about
  404 GiB for the sampled existing gzip files. These estimates are uncertain
  because the sample is small; the pipeline still uses gzip and has not been
  changed to use `zstd`. See `performance_experiments/README.md` for details.
