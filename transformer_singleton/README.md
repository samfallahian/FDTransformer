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
(the commands will be given when training is done).

## Training progress (in progress, started 2026-12-13)

The field was built at
`/Users/kkreth/PycharmProjects/data/transformer_singleton/field_centre3` and
training is running with the command above.

**Reading the epoch line.** `train` and `val` are mean squared errors on the
latents. For the singleton the latents *are* velocities, so they are in (m/s)²:
val 8.39e-6 at epoch 3 is an RMS of about 2.9e-3 m/s, the same scale as the L2
lines. They only look three orders of magnitude smaller because they are
squared. Do not compare `val` across sizes: each size has its own latent units.
Compare the m/s L2 lines.

**Teacher-forced final-frame L2 (m/s), same validation windows for all sizes**

| run | epoch 1 | epoch 2 | epoch 3 | epoch 50 | linear baseline | epoch 3 ÷ linear | epoch 50 ÷ linear |
|---|---|---|---|---|---|---|---|
| Small 3×3×3 (run 3) | 4.052e-3 | 3.307e-3 | 3.047e-3 | 2.073e-3 | 2.096e-3 | 1.45× | **0.99×** |
| Large 5×5×5 (retrained) | 3.905e-3 | 3.060e-3 | 2.583e-3 | 1.299e-3 | 1.064e-3 | 2.43× | 1.22× |
| **Singleton** | 3.823e-3 | 3.326e-3 | 2.887e-3 | — | 1.855e-3 | 1.56× | — |

Persistence is 4.224e-3 for every size (singleton: latent persistence = true
persistence, ceiling 0, as the identity codec requires). At epoch 3 the
singleton's all-frames L2 is 2.260e-3 against linear 1.828e-3 (1.24×).

- **A sound start.** The singleton is already lower than small run 3 at the
  same epoch, and 32% below persistence.
- **Beating linear teacher-forced is a close call.** Small run 3 fell about 32%
  from epoch 3 to epoch 50; the singleton needs about 36%. If it follows the
  same curve it ends just short, around 1.96e-3. The singleton's linear bar is
  stronger than the small cube's (no codec error on its inputs), as the Large
  5×5×5 (retrained)'s was (v1's more accurate codec).
- **The free-running rollouts are the deciding test.** Small and large both beat
  the free-running linear model by a wide margin at long horizons, whatever the
  teacher-forced comparison showed.

## What to expect and how to read it

- **The bar is higher.** The teacher-forced linear baseline on true velocities
  is about 1.84e-3 m/s (measured earlier on 400 validation windows), against
  2.10e-3 for small-cube latents and 1.06e-3 for v1's latents. Latent persistence
  is about 4.22e-3 (= true persistence).
- **Singleton matches small** → the 3×3×3 neighbourhood adds little beyond the
  x-line and time history; the cheapest input suffices.
- **Singleton is worse than small** → the y/z neighbourhood carries real
  information. Small vs large already showed that more neighbourhood (with a
  better codec) does not help free-running at this budget, so a worse singleton
  would place the best size in the middle.
- **Stability:** the divergent-window count (component RMSE > 0.1 m/s at any
  horizon) is reported for every size. Large had 3 of 2,000 window-rollouts;
  small had none.

## Still to do

- Finish training (in progress), then run the three rollouts.
- `transformer_singleton/plot_results.py`: three-size figures (singleton, small,
  large) on identical windows, reusing the helpers in
  `transformer_smaller_cube/plot_results.py`. Written once results exist, so that
  it is checked against real outputs.
- Three-way paired analysis and the write-up (roadmap 8).
