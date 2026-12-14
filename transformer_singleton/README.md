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

## Next: free-running rollouts

The same protocol as the other two sizes: v1's evaluation windows
(`evaluation_all_frames_1000.h5`), seed 42, KV-cached forward, paired bootstrap.
The singleton field shares the small cube's grid, so the small cube's
`eval_windows_1000.npz` index is used directly. Each refuses to overwrite an
existing output directory.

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

**How to read the outcome** (compared pairwise on identical windows)

- **Singleton ≤ small free-running** → the codec-limit reading holds over long
  horizons too, and the cheapest input is the best one.
- **Singleton worse than small free-running, despite the teacher-forced lead** →
  the neighbourhood helps keep rollouts on track (error accumulation), even
  though it does not help one step ahead.
- **Stability:** count divergent windows (component RMSE > 0.1 m/s at any
  horizon). Large had 3 of 2,000 window-rollouts; small had none.

## Still to do

1. Run the three rollouts above (into `transformer_singleton/rollouts/`).
2. Extend `plot_results.py` with three-size free-running figures on identical
   windows: error vs horizon with 95% bands (60→20, 1→79), paired ratios
   singleton ÷ small and singleton ÷ large, per-window paired scatter with
   divergent windows marked, and a three-size headline bar chart.
3. Three-way paired analysis in this README and the root README.
4. Write-up (roadmap 8): accuracy against persistence (teacher-forced and
   free-running), against v1 (published) at equal and unequal budget, the
   codec-floor argument, and training cost.
5. For publication robustness (to decide): repeat seeds per size, re-score
   teacher-forced on all 2,000 validation windows with a paired bootstrap, and
   possibly a longer singleton run, since it was still improving.
