# Singleton (centre-only) transformer: the third input size (v2b)

> Part of the v2 three-size study: large 5×5×5 (v1 (published) in `transformer/`,
> and the Large 5×5×5 (retrained) in `transformer_smaller_cube/`), small 3×3×3
> (`transformer_smaller_cube/`), and this one, a single grid point. See the root
> `README.md` for the study as a whole.

The singleton transformer sees **only the centre velocity (u, v, w) of each grid
point**: no neighbourhood cube and no encoder. Each token is those 3 numbers plus
the usual 5 metadata values (x, y, z, relative time, flow parameter), so the token
width is 8. Small is 15 and large is 52. A window is still the 26-point x-line over
80 frames (2,080 tokens), so the model can still attend along x and through time.
What it loses is the y/z neighbourhood (and the extra x-neighbours inside a
cube), and what it gains is that there is no encoder error at all.

## Design: one code path for all three sizes

The singleton reuses `transformer_smaller_cube/train.py` and `rollout.py`
**unchanged**. They talk to a codec only through `latent_dim` and `decode()`, read
from the field manifest, so the singleton only needs two things:

| file | what it is |
|---|---|
| `identity_decoder.py` | A pass-through "codec": `latent_dim` 3, `decode(x) = x`, centre index 0. Writes `identity_decoder_scripted.pt` (TorchScript, committed so its sha256 in the field manifest is stable). |
| `build_field.py` | Lays out a field in the `transformer_smaller_cube/common.py` format whose "latents" are the centre velocity. It hard-links `centre.npy` (as both `latents.npy` and `centre.npy`), `present.npy` and `v1_latent1.npy` from the small-cube field, so there is no new data pass and no extra disk. It takes about 7 s. |

So the model (`OrderedTransformerV1`), objective (`--predict-delta`), input scaling
(`--normalize`), training windows (v1's, recovered by
`transformer_smaller_cube/index_v1_windows.py`), budget, evaluation windows and
metrics are the same for all three sizes. Only the input changes. For the paper:
all three sizes went through the same training and evaluation code.

**Properties that follow from the identity codec** (checked by the build and the
tests):
- "Latent persistence" is identical to true persistence (no codec error).
- The reconstruction ceiling is exactly 0 in teacher-forced validation. In
  rollouts, which score against the physical originals of the evaluation file,
  float32 rounding in the unit conversion leaves about 1e-8 m/s.
- The truth (`centre.npy`, `present.npy`) is bit-identical to the small and large
  fields (`--verify-field`), so all three sizes are scored against the same
  numbers.

Shared changes made for this (outside this directory):
`transformer_smaller_cube/common.py` gained `INPUT_SIZES` / `input_size()`, so the
training and rollout banners, plot titles and `summary.json` name the size from
the manifest's `input_size`. The size palette key `centroid` became `singleton`
(`#84b9f3`, the light end of the validated ordinal blue ramp).

## Checks run (2026-12-13)

- **Field build** on the real data (to /tmp): 6.7 s, hard links, truth
  bit-identical to `field_v1_latent47` in all 10 cases, decoder check
  max |decoded − stored centre| = 0.
- **Training smoke** (7p8 windows only, 14 steps, MPS): 4,769,283 parameters,
  6.9 windows/s. Latent persistence and true persistence both 4.451e-3 (equal, as
  they must be), ceiling 0.000, transformer +1.43% over persistence at step 14.
  The teacher-forced linear baseline on this subset is 1.95e-3.
- **Rollout smoke** (4 windows, 60→20): runs, banner "SINGLETON 1x1x1",
  `summary.json` records `input_size: singleton`.
- **Tests:** `unit_tests/test_transformer_singleton.py` (6 tests: identity round
  trip, rejection of non-identity decoders, size labels, field layout and
  manifest, truth verification against other fields, and train/resume on a
  singleton field with latent persistence == persistence and ceiling 0).

## Commands

Run from the repository root. All scripts use tqdm bars, coloured logs and
rainbow banners. Training prints the input size and FROM SCRATCH / RESUMED banners.

```bash
cd /Users/kkreth/PycharmProjects/FDTransformer

# 1. Singleton field from the small-cube field (~7 s, hard links, no extra disk)
env PYTHONDONTWRITEBYTECODE=1 .venv-og-validation/bin/python transformer_singleton/build_field.py \
  --source-field /Users/kkreth/PycharmProjects/data/transformer_smaller_cube/field_latent10_ft1 \
  --verify-field /Users/kkreth/PycharmProjects/data/transformer_smaller_cube/field_v1_latent47 \
  --output-dir   /Users/kkreth/PycharmProjects/data/transformer_singleton/field_centre3

# 2. Train with the exact settings of small run 3 and the Large 5×5×5 (retrained) (~8 h on MPS)
caffeinate -i env PYTHONDONTWRITEBYTECODE=1 .venv-og-validation/bin/python transformer_smaller_cube/train.py \
  --field-dir   /Users/kkreth/PycharmProjects/data/transformer_singleton/field_centre3 \
  --train-index /Users/kkreth/PycharmProjects/data/transformer_smaller_cube/train_windows_all.npz \
  --val-index   /Users/kkreth/PycharmProjects/data/transformer_smaller_cube/val_windows_2000.npz \
  --output-dir  transformer_singleton/runs/singleton_centre3_delta_norm_e50x4000 \
  --predict-delta --normalize \
  --epochs 50 --windows-per-epoch 4000 --val-windows 400 \
  --batch-size 8 --accum-steps 4 --lr 1e-4 --device mps
```

Resume after an interruption: the same training command plus
`--resume transformer_singleton/runs/singleton_centre3_delta_norm_e50x4000/last.pt`.

Then the three rollouts, with the same settings as for the other two sizes, into
`transformer_singleton/rollouts/singleton_delta_norm_e50_{ctx60_h20_n1000, ctx1_h79_n100, ctx1_h79_n1000}`
(commands in "Next: free-running rollouts" below).

## Training result (complete, 2026-12-14)

Run `runs/singleton_centre3_delta_norm_e50x4000` (best.pt, history.csv,
summary.json committed; last.pt is git-ignored): 50 epochs × 4,000 windows =
6,250 optimiser steps, 8 h 03 min on MPS (about 7 windows/s), 4,769,283
parameters. Best epoch 50 (val MSE 2.65e-6 (m/s)²); still improving at the end.
The field is `/Users/kkreth/PycharmProjects/data/transformer_singleton/field_centre3`.

**Teacher-forced metrics at epoch 50, m/s, 400 validation windows (the same windows
and truth for all three sizes)**

| final frame | Singleton | Small 3×3×3 (run 3) | Large 5×5×5 (retrained) |
|---|---|---|---|
| transformer L2 | **1.281e-3** | 2.073e-3 | 1.299e-3 |
| transformer RMSE | **7.40e-4** | 1.197e-3 | 7.50e-4 |
| transformer MAE | **4.25e-4** | 7.76e-4 | 4.33e-4 |
| own linear baseline L2 | 1.855e-3 | 2.096e-3 | 1.064e-3 |
| transformer ÷ own linear | **0.69** | 0.99 | 1.22 |
| codec ceiling L2 | 0 (no codec) | 1.795e-3 | 4.62e-4 |
| gain over latent persistence | 69.7% | 52.8% | 69.4% |
| gain over true persistence (4.224e-3) | 69.7% | 50.9% | 69.2% |
| first epoch below own linear (final / all frames) | 10 / 7 | 35 / 40 | never |
| training time / parameters | 8.05 h / 4.77M | 8.30 h / 4.77M | 8.44 h / 4.79M |

All frames: singleton L2 1.255e-3 (RMSE 7.25e-4, MAE 4.24e-4) against linear
1.828e-3 (0.69×), +70.0% over persistence.

![three sizes, teacher-forced](figures/figS1_training_three_sizes.png)

`figures/figS1_training_three_sizes.png` (`plot_results.py`): error per epoch,
the ratio to each size's own linear baseline, and the epoch-50 error budget
(codec ceiling | transformer | linear) per size.

**Reading**

- **The singleton beats its linear baseline by 31%,** the only size that clearly
  does teacher-forced (small: 1%, from epoch 35; large: never, 22% worse). It
  crossed at epoch 10, much earlier than projected at epoch 3 (the ~1.96e-3
  projection from small run 3's curve was wrong: the singleton fell faster,
  with steep drops around epochs 4–6 and 17–20).
- **The singleton equals the Large 5×5×5 (retrained) and is 38% better than the
  small cube,** with 3 numbers per point instead of 47 or 10 latents and no
  encoder. The singleton vs large difference (1.281 vs 1.299, 1.4%) is within
  what a single seed on 400 windows can resolve; treat them as equal.
- **The small cube is limited by its codec, not by its neighbourhood.** Its
  encoder alone loses 1.79e-3 (the ceiling), which is more than the singleton
  transformer's whole error. The extra y/z neighbourhood of the 3×3×3 cube does
  not make up for what the 10-latent compression throws away.
- **The 5×5×5 neighbourhood adds nothing teacher-forced at this budget.** The
  large model has v1's accurate codec (ceiling 4.6e-4) and 47 latents of
  neighbourhood, yet ends level with the singleton.
- **"Own linear baseline" is a different bar per size.** The lowest number on
  the board is the large's linear model (1.064e-3): one step ahead, a linear map
  on v1's 47 latents is very strong. Free-running, that same linear model was no
  better than persistence by h20 (30.5e-3 vs 30.2e-3). Teacher-forced numbers
  rank one-step skill; the rollouts decide forecasting skill.

**Caveats.** One seed per size; teacher-forced numbers are on 400 windows with
no confidence interval yet; the singleton was still improving at epoch 50 (so
were the others, more slowly: last-5-epoch change singleton −1.8%, small 0.1%,
large −0.9%).

**Reading the epoch line** (asked during training). `train` and `val` are mean
squared errors on the latents. For the singleton the latents *are* velocities,
so they are in (m/s)²: val 8.39e-6 at epoch 3 is an RMS of about 2.9e-3 m/s, the
same scale as the L2 lines; they only look three orders of magnitude smaller
because they are squared. Do not compare `val` across sizes (each has its own
latent units); compare the m/s L2 lines.

## Free-running rollouts (complete, 2026-12-14)

The same protocol as the other two sizes: v1's evaluation windows
(`evaluation_all_frames_1000.h5`), seed 42, KV-cached forward, paired bootstrap.
The singleton field shares the small cube's grid, so the small cube's
`eval_windows_1000.npz` index is used directly. Outputs (committed) in
`rollouts/singleton_delta_norm_e50_{ctx60_h20_n1000, ctx1_h79_n100, ctx1_h79_n1000}`;
v1's windows were confirmed identical for 60→20 and 1→79 n100. Run times 3.4 min,
0.9 min and 8.5 min on MPS. Commands used:

```bash
cd /Users/kkreth/PycharmProjects/FDTransformer

# 60 observed -> 20 generated, all 1,000 windows
caffeinate -i env PYTHONDONTWRITEBYTECODE=1 .venv-og-validation/bin/python transformer_smaller_cube/rollout.py \
  --checkpoint transformer_singleton/runs/singleton_centre3_delta_norm_e50x4000/best.pt \
  --field-dir  /Users/kkreth/PycharmProjects/data/transformer_singleton/field_centre3 \
  --eval-index /Users/kkreth/PycharmProjects/data/transformer_smaller_cube/eval_windows_1000.npz \
  --eval-h5    /Users/kkreth/PycharmProjects/data/evaluation_all_frames_1000.h5 \
  --output-dir transformer_singleton/rollouts/singleton_delta_norm_e50_ctx60_h20_n1000 \
  --context-frames 60 --horizons 20 --samples 1000 --batch-size 50 --device mps

# 1 observed -> 79 generated, v1's 100 windows
caffeinate -i env PYTHONDONTWRITEBYTECODE=1 .venv-og-validation/bin/python transformer_smaller_cube/rollout.py \
  --checkpoint transformer_singleton/runs/singleton_centre3_delta_norm_e50x4000/best.pt \
  --field-dir  /Users/kkreth/PycharmProjects/data/transformer_singleton/field_centre3 \
  --eval-index /Users/kkreth/PycharmProjects/data/transformer_smaller_cube/eval_windows_1000.npz \
  --eval-h5    /Users/kkreth/PycharmProjects/data/evaluation_all_frames_1000.h5 \
  --output-dir transformer_singleton/rollouts/singleton_delta_norm_e50_ctx1_h79_n100 \
  --context-frames 1 --horizons 79 --samples 100 --batch-size 50 --device mps

# 1 observed -> 79 generated, all 1,000 windows
caffeinate -i env PYTHONDONTWRITEBYTECODE=1 .venv-og-validation/bin/python transformer_smaller_cube/rollout.py \
  --checkpoint transformer_singleton/runs/singleton_centre3_delta_norm_e50x4000/best.pt \
  --field-dir  /Users/kkreth/PycharmProjects/data/transformer_singleton/field_centre3 \
  --eval-index /Users/kkreth/PycharmProjects/data/transformer_smaller_cube/eval_windows_1000.npz \
  --eval-h5    /Users/kkreth/PycharmProjects/data/evaluation_all_frames_1000.h5 \
  --output-dir transformer_singleton/rollouts/singleton_delta_norm_e50_ctx1_h79_n1000 \
  --context-frames 1 --horizons 79 --samples 1000 --batch-size 50 --device mps
```

**Global centroid L2 (×10⁻³ m/s), 1,000 windows, identical for every column**

| setting, horizon | Singleton | Small 3×3×3 | Large 5×5×5 (retrained) | large, divergent removed | linear (singleton inputs) | true persistence |
|---|---|---|---|---|---|---|
| 60→20, h1 | 3.90 | 4.11 | **3.77** | 3.77 | 4.23 | 4.24 |
| 60→20, h5 | 8.08 | **7.91** | 7.95 | 7.93 | 12.52 | 11.67 |
| 60→20, h10 | 10.04 | **9.60** | 10.40 | 9.92 | 20.42 | 18.28 |
| 60→20, h20 | 14.00 | **12.99** | 20.73 | 13.71 | 32.93 | 30.16 |
| 1→79, h1 | 4.23 | 4.30 | **4.06** | 4.05 | 4.23 | 4.23 |
| 1→79, h20 | 14.62 | **13.36** | 13.93 | 13.83 | 30.49 | 30.49 |
| 1→79, h79 | **27.93** | 28.49 | 48.09 | 31.81 | 49.12 | 49.11 |

**Paired ratios, singleton ÷ other size (95% paired bootstrap interval over windows)**

| setting, horizon | ÷ Small | ÷ Large | ÷ Large, divergent removed |
|---|---|---|---|
| 60→20, h1 | **0.949** [0.939, 0.960] | 1.036 [1.028, 1.044] | 1.036 |
| 60→20, h5 | 1.022 [1.012, 1.032] | 1.016 [1.005, 1.027] | 1.017 |
| 60→20, h10 | 1.045 [1.032, 1.059] | 0.966 [0.885, 1.021] | 1.010 |
| 60→20, h20 | 1.078 [1.058, 1.097] | **0.675** [0.457, 1.033] | 1.017 |
| 1→79, h1 | 0.983 [0.971, 0.996] | 1.041 [1.031, 1.052] | 1.042 |
| 1→79, h5 | 1.052 [1.041, 1.063] | 1.026 [1.015, 1.038] | 1.027 |
| 1→79, h20 | 1.094 [1.073, 1.116] | 1.049 [1.026, 1.073] | 1.052 |
| 1→79, h79 | **0.980** [0.965, 0.997] | **0.581** [0.402, 0.890] | **0.878** |

**Divergent windows** (component RMSE > 0.1 m/s at any horizon): singleton **0 of
2,000** window-rollouts, small 0, large 3 (926 in 60→20; 594 and 769 in 1→79).
Per window at the final horizon the singleton is worse than small in 64% (60→20)
and 53% (1→79) of windows, and worse than large in 51% and 42%.

**Against v1 (published), same windows:** 60→20 v1 is 9.9× the singleton's
error at h1 and 2.3× at h20. 1→79 (v1's 100 windows): 7.6× at h1, 3.1× at h20,
1.5× at h79 (singleton 26.2e-3 vs v1 39.7e-3; small 1.6×, large 1.4× on the same
100 windows).

**Figures** (`plot_results.py`, PNG + PDF in `figures/`):

| figure | shows |
|---|---|
| `figS2_rollouts_three_sizes.png` | error vs horizon, both settings, all three sizes with 95% bands, persistence, linear, v1 |
| `figS3_paired_ratios.png` | singleton ÷ small and singleton ÷ large vs horizon, paired 95% interval |
| `figS4_per_window.png` | per-window final-horizon error, singleton vs small (top) and vs large (bottom) |
| `figS5_headline.png` | bars at the first and last horizon of both settings, all methods |

![three sizes, free-running](figures/figS2_rollouts_three_sizes.png)
![paired ratios](figures/figS3_paired_ratios.png)

**Reading**

- **Free-running, input size matters little.** The three sizes stay within about
  10% of each other at every horizon in typical windows. All beat persistence and
  linear by about 2× at h20 and 1.8× at h79, and beat v1 (published) by 1.5–10×.
- **The singleton's 38% teacher-forced lead over the small cube does not carry
  over.** It is better one step ahead (5% at h1 with 60 observed frames) and at
  the end of the long rollout (2% at h79), but 2–9% worse in between (h5–h20;
  every interval excludes 1). This fits the earlier observation that the codec
  floor matters only at short horizons: one step ahead the small cube pays its
  encoder error, while over a rollout the error is dominated by the dynamics,
  where the 3×3×3 neighbourhood gives a small mid-horizon edge.
- **Against the Large 5×5×5 (retrained)** the singleton is 2–5% worse in typical
  windows up to h20, and 12% better at h79 even with the large model's divergent
  windows removed. Counting them, it is far better at long horizons.
- **Stability is the clearest size effect.** The singleton and small never
  diverge in 2,000 window-rollouts each; the large does 3 times, and those 3
  windows carry most of its long-horizon error.
- **For the paper:** the cheapest input (3 numbers per point, no encoder, no
  encoder training) is as good as the 3×3×3 and better than the 5×5×5 over long
  horizons, stable, and the clear winner one step ahead. The small cube's
  mid-horizon edge (5–9%) is the only measurable benefit of a neighbourhood.

**Caveats.** One training seed per size. The intervals cover the choice of
windows, not training randomness, so differences of a few percent (singleton vs
small at h5–h20) need repeated seeds before they can be claimed. The singleton
was still improving at epoch 50.

## Still to do

1. Write-up (roadmap 8): accuracy against persistence (teacher-forced and
   free-running), against v1 (published), the codec-floor argument (one-step vs
   rollout), stability, and training cost (8.05 / 8.30 / 8.44 h, ~4.8M
   parameters each; the singleton needs no encoder training at all).
2. Publication robustness (roadmap 9, to decide): repeat seeds per size (needed
   before claiming the few-percent singleton vs small differences); re-score
   teacher-forced on all 2,000 validation windows with a paired bootstrap; a
   longer singleton run.
