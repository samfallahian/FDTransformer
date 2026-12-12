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

**Next run** (about 9.5 h on MPS, 50 epochs × 4,000 windows = 6,250 optimiser
steps; `caffeinate -i` keeps the Mac awake):

```bash
cd /Users/kkreth/PycharmProjects/FDTransformer
caffeinate -i env PYTHONDONTWRITEBYTECODE=1 .venv-og-validation/bin/python transformer_smaller_cube/train.py \
  --field-dir   /Users/kkreth/PycharmProjects/data/transformer_smaller_cube/field_latent10_ft1 \
  --train-index /Users/kkreth/PycharmProjects/data/transformer_smaller_cube/train_windows_all.npz \
  --val-index   /Users/kkreth/PycharmProjects/data/transformer_smaller_cube/val_windows_2000.npz \
  --output-dir  transformer_smaller_cube/runs/small_latent10_e50x4000 \
  --epochs 50 --windows-per-epoch 4000 --val-windows 400 \
  --batch-size 8 --accum-steps 4 --lr 1e-4 --device mps
```

If it stops, resume with the same command plus
`--resume transformer_smaller_cube/runs/small_latent10_e50x4000/last.pt`.

### What to watch

The final-frame line printed after each epoch:

- **Green:** the transformer's teacher-forced L2 is below persistence (~4.3e-3 m/s).
- **Red:** it is not yet.

The small cube's room to win at one step is about 3.9e-3 m/s for its learned
dynamics, after the 1.76e-3 encoder floor (errors add roughly in quadrature).
If the line is still well above persistence after about 10 epochs (~2 h), stop
and rethink rather than finishing all 50.

## Not done yet

- Free-running (autoregressive) rollouts on the v1 evaluation windows, scored
  like `transformer/compare_v1_rollout.py`. Comparing them with the
  teacher-forced numbers shows whether rollout or representation limits skill.
- A teacher-forced one-step baseline for v1 on the same validation windows.
- A large-size (v1) control trained at the same reduced budget.
