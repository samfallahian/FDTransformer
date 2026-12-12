# v2 Small-Cube Encoder (3×3×3)

> **Three-size study:** this is the **small (3×3×3)** input size. See "Version 2" in the
> root `README.md` for all three sizes (large 5×5×5, small 3×3×3, centroid only).

Part of the **v2** study (see the root `README.md`). The v1 encoder compresses a
5×5×5 velocity cube (radius 2, 375 values) into 47 latents. This encoder uses
only the inner 3×3×3 cube (radius 1, 27 points × 3 components = **81 values**)
around each centroid.

## Design choices

| | v1 (`encoder/autoencoderGEN3`) | v2 small cube |
| --- | --- | --- |
| Cube | 5×5×5, radius 2 | 3×3×3, radius 1 |
| Input values | 375 | 81 |
| Latent | 47 | **10** (default) |
| Compression | 7.98× | 8.1× |
| Architecture | AttentionSE 375→250→150→100→47 | AttentionSE 81→54→32→22→10 |
| Loss / optimiser | MSE + 5e-5·mean(z²), Adam 1e-4, batch 4096 | same |
| Training rows | 2,000,000 | 100,000 (+100,000 validation) |

The latent size is chosen to keep v1's compression ratio (375/47 ≈ 8×; 81/10 =
8.1×). For a 10× ratio, pass `--latent-dim 8` (81/8 = 10.1×). Hidden widths keep
v1's fractions of the input width. The 81 columns are selected by name
(`velocity_dx_{m1,0,p1}_dy_…_dz_…_{x,y,z}`), in the same order as the 375-column
cube (`cube_columns.py`). Values are the scaled velocities stored in the cube
files, not m/s.

## Files

- `cube_columns.py` — 81 column names, centre-point index, default latent size.
- `build_dataset.py` — samples train/validation sets from existing cube files.
- `models.py` — `SmallCubeAttentionSE`.
- `train.py` — trains, saves best checkpoint, TorchScript, history and summary.
- `console.py` — coloured, tqdm-safe logging (and rainbow banners) shared by the scripts.
- `metrics.py` — error metrics, reusing `performance_experiments/autoencoder_baseline.errors`.
- `compare_encoders.py` — v1 vs v2 reconstruction error on the same centroids.
- Tests: `unit_tests/test_encoder_smaller_cube.py`.

## 1. Build the dataset

Selects 2,000 random frame files from `Final_Cubed_OG_Data_wLatent`, gives 1,000
to each split (**no frame file is shared between train and validation**) and
samples 100 centroids per file without replacement. Train and validation still
come from the same 10 flow speeds, so this tests generalisation to new frames,
not to new flow conditions. Outputs are `.npz` files plus `manifest.json`, which
records every source file and row so each sample can be traced back.

```bash
cd /Users/kkreth/PycharmProjects/FDTransformer
python encoder_smaller_cube/build_dataset.py \
  --source-root /Users/kkreth/PycharmProjects/data/Final_Cubed_OG_Data_wLatent \
  --output-dir  /Users/kkreth/PycharmProjects/data/encoder_smaller_cube
```

Built on 2026-12-12 with seed 42 (53 s with 8 workers): 100,000 × 81 rows per
split, all 10 speeds represented in both (82–119 files per speed), mean ≈ 0.493,
std ≈ 0.109 in scaled units. The script will not overwrite existing outputs.

## 2. Train

```bash
python encoder_smaller_cube/train.py \
  --data-dir   /Users/kkreth/PycharmProjects/data/encoder_smaller_cube \
  --output-dir encoder_smaller_cube/runs/<new_name> \
  --device auto
```

Defaults match v1: Adam, lr 1e-4, constant LR, batch 4096, dropout 0.2, 500
epochs, patience 50. Extra options:

- `--init-from runs/<old>/best.pt` warm-starts from earlier weights. Only the
  weights carry over; the optimiser and LR schedule start fresh. The latent size
  is taken from the checkpoint. Before training starts, the run logs the loaded
  model's validation metrics, which proves the weights loaded.
- `--scheduler {none,cosine,plateau}`, `--warmup-epochs`, `--min-lr`.

A **rainbow banner** says `WARM START from …` or `TRAINING FROM SCRATCH`, and
another rainbow line marks the end of the run. Both splits are moved to the
device once and shuffled there, and losses are read back once per epoch, so there
is no per-batch CPU/GPU sync. Progress bars cover epochs, batches and validation.
Log lines are colour-coded: green means a new best validation loss, yellow means
no improvement. `--no-progress` hides the bars. Colour turns off when output is
not a terminal or `NO_COLOR` is set. Smoke test: `--limit 2000 --epochs 3`. Only
load checkpoints you trust.

### Errors reported

These are the project's existing definitions (`performance_experiments/autoencoder_baseline.errors`),
converted to m/s with `helpers.TransformLatent.FloatConverter`:

| Key | Meaning |
| --- | --- |
| `global_centroid_l2` | sqrt(mean squared velocity-vector error), the RMS L2 |
| `mean_centroid_l2` | mean velocity-vector error norm, the mean L2 |
| `component_rmse` | sqrt(mean squared component error) |
| `component_mae` | mean absolute component error |

`history.csv` logs all four for the centre point at every epoch.
`summary.json` gives all four for train and validation, at the centre and over
all 27 inner points, plus the RMSE over the 81 values in scaled units
(`rmse_scaled_all_81`). The first run recorded only scaled-unit RMSE; that gap
is now fixed. Unconverted scaled centre values match the stored physical
`original_v*` to within 3e-8 m/s.

## 3. Compare with the v1 encoder

```bash
python encoder_smaller_cube/compare_encoders.py \
  --data-dir    /Users/kkreth/PycharmProjects/data/encoder_smaller_cube \
  --source-root /Users/kkreth/PycharmProjects/data/Final_Cubed_OG_Data_wLatent \
  --v2-model    encoder_smaller_cube/runs/<run>/best_scripted.pt \
  --output-dir  encoder_smaller_cube/comparisons/<run>
```

The script scores both encoders on the same 100,000 v2 validation centroids. It
traces each centroid back to its source row and checks that the source values
match the stored validation cube exactly. v1 is scored by decoding the stored
`latent_1..47` (what the v1 transformer consumed). The centre is scored against
physical `original_v*`, as in the v1 autoencoder baseline. **Bias:** v1's 2M
training rows were drawn from the same frame files with no file-level hold-out,
so v1 may have seen these frames. v2 has not.

### Results: first run (`runs/latent10_seed42`)

From scratch with v1 defaults. Best epoch 373 of 423 (early stop), 5.4 min on
MPS, 37,891 parameters. Errors in m/s, from `comparisons/latent10_seed42/summary.json`:

| Metric | v1 5×5×5 → 47 | v2 3×3×3 → 10 | v2 / v1 |
| --- | ---: | ---: | ---: |
| Centre `global_centroid_l2` | 4.360e-04 | 3.346e-03 | 7.7 |
| Centre `mean_centroid_l2` | 3.453e-04 | 2.874e-03 | 8.3 |
| Centre `component_rmse` | 2.517e-04 | 1.932e-03 | 7.7 |
| Centre `component_mae` | 1.720e-04 | 1.400e-03 | 8.1 |
| 27-point `global_centroid_l2` | 4.683e-04 | 1.117e-02 | 23.8 |
| 27-point `mean_centroid_l2` | 3.647e-04 | 8.000e-03 | 21.9 |
| 27-point `component_rmse` | 2.704e-04 | 6.447e-03 | 23.8 |
| 27-point `component_mae` | 1.812e-04 | 3.959e-03 | 21.8 |
| RMSE, 81 inner values (scaled) | 5.860e-04 | 1.398e-02 | 23.9 |

v1's centre L2 here (4.36e-4 m/s) agrees with its 4.75e-4 on the evaluation set
(`performance_experiments/autoencoder_baseline_10000`). For scale, the v1
transformer's forecast error is ~3–4e-2 m/s, so even this first v2 encoder adds
about 10× less error than the forecast itself.

### Diagnosis and tuning (2026-12-12)

- **Underfitting, not overfitting.** Train loss ≈ validation loss (~2.0e-4),
  and the run stalled at an 81-value RMSE of ~1.40e-2 from epoch ~280.
- **Linear PCA beats it.** PCA fitted on the training cubes reaches validation
  RMSE (scaled, 81 values) of 1.36e-2 with 3 components, 4.29e-3 with 10, and
  7.8e-5 with 47. The first run only matched PCA with 3 components, even though
  all 10 latents were in use (std 0.07–0.17, none saturated). The network is
  optimisation-limited.
- **Short warm-start probes** from `runs/latent10_seed42/best.pt`, cosine LR,
  validation set:

  | Probe | Epochs | RMSE 81 (scaled) | Centre L2 (m/s) |
  | --- | ---: | ---: | ---: |
  | starting point | — | 1.398e-02 | 3.346e-03 |
  | lr 1e-3, dropout 0.2, batch 1024 | 20 | 1.400e-02 | 3.375e-03 |
  | lr 3e-3, dropout 0, batch 1024 | 20 | 1.384e-02 | 2.943e-03 |
  | lr 3e-4, dropout 0, batch 1024 | 20 | 1.367e-02 | 2.164e-03 |
  | lr 1e-3, dropout 0, batch 1024 | 100 | 1.120e-02 | 2.155e-03 |
  | **lr 1e-3, dropout 0, batch 256** | 100 (6.2 min) | **8.086e-03** | **1.893e-03** |

  Dropout 0.2 blocks progress in this small model, lr 3e-3 is unstable, and more
  optimiser steps (smaller batches) help most. The loss drops in steps as the
  model escapes plateaus, so longer runs should keep improving.

### Results: warm-started run (`runs/latent10_seed42_ft1`)

Warm-started from `runs/latent10_seed42/best.pt`: lr 1e-3, cosine schedule to
1e-6 with 3 warm-up epochs, batch 256, dropout 0, 300 epochs, no early stopping.
The run took 18.2 min on MPS. The best epoch was 297; validation flattened as
the LR reached its floor, so the run converged. Metrics are from `train.py`'s
`summary.json`, in m/s, against unconverted cube values (equal to the physical
originals to within 3e-8 m/s):

| Validation metric | First run | Warm-started run | Change |
| --- | ---: | ---: | ---: |
| Centre `global_centroid_l2` | 3.346e-03 | **1.761e-03** | −47% |
| Centre `mean_centroid_l2` | 2.874e-03 | **1.361e-03** | −53% |
| Centre `component_rmse` | 1.932e-03 | **1.017e-03** | −47% |
| Centre `component_mae` | 1.400e-03 | **6.737e-04** | −52% |
| 27-point `global_centroid_l2` | 1.117e-02 | **3.132e-03** | −72% |
| 27-point `mean_centroid_l2` | 8.000e-03 | **2.290e-03** | −71% |
| 27-point `component_rmse` | 6.447e-03 | **1.808e-03** | −72% |
| 27-point `component_mae` | 3.959e-03 | **1.135e-03** | −71% |
| RMSE, 81 values (scaled) | 1.398e-02 | **3.919e-03** | −72% |

- **It now beats linear PCA:** 3.92e-3 against 4.29e-3 for PCA with 10 components (scaled RMSE).
- **No overfitting:** the training set's centre L2 is 1.748e-3, against 1.761e-3 on validation.
### Confirmed comparison with v1 (`comparisons/latent10_seed42_ft1`)

Same 100,000 validation centroids from 1,000 source files. The centre is scored
against physical `original_v*`; unconverted values differ from the originals by
at most 2.98e-8 m/s. The v2 model's SHA-256 (`095253d8…`) matches the committed
`runs/latent10_seed42_ft1/best_scripted.pt`. Errors in m/s:

| Metric | v1 5×5×5 → 47 | v2 3×3×3 → 10 | v2 / v1 | First run's v2 / v1 |
| --- | ---: | ---: | ---: | ---: |
| Centre `global_centroid_l2` | 4.360e-04 | 1.761e-03 | **4.0** | 7.7 |
| Centre `mean_centroid_l2` | 3.453e-04 | 1.361e-03 | **3.9** | 8.3 |
| Centre `component_rmse` | 2.517e-04 | 1.017e-03 | **4.0** | 7.7 |
| Centre `component_mae` | 1.720e-04 | 6.737e-04 | **3.9** | 8.1 |
| 27-point `global_centroid_l2` | 4.683e-04 | 3.132e-03 | **6.7** | 23.8 |
| 27-point `mean_centroid_l2` | 3.647e-04 | 2.290e-03 | **6.3** | 21.9 |
| 27-point `component_rmse` | 2.704e-04 | 1.808e-03 | **6.7** | 23.8 |
| 27-point `component_mae` | 1.812e-04 | 1.135e-03 | **6.3** | 21.8 |
| RMSE, 81 values (scaled) | 5.860e-04 | 3.919e-03 | **6.7** | 23.9 |

The centre metrics are identical to the ones `train.py` reported, which
confirms that scoring against unconverted cube values and against physical
originals agree.

**Interpretation.**

1. **v1 still reconstructs better, by 4× at the centre and 6–7× over the cube.**
   The comparison favours v1, for three reasons:
   - v1 may have trained on these frames;
   - v1 trained on 20× more rows (2M vs 100k) for far longer;
   - v1 has 4.7× more latents in absolute terms, though the same number per
     point (0.38 per point for v1, 0.37 for v2).
2. **v2 is better at the centre than at the edges.** Its centre error is 1.8×
   lower than its 27-point error; v1's is nearly uniform (0.93×). The centre is
   what the transformer is scored on, so the smaller cube puts its accuracy
   where it matters.
3. **Reconstruction is not the bottleneck for forecasting.** v2's centre error
   (1.76e-3 m/s) is about 20× below the v1 transformer's forecast error (~3–4e-2
   m/s). It is also 2.4× below persistence's error at horizon 1 (4.3e-3 m/s).
   If a small-cube transformer forecasts worse than v1, the cause will be the
   dynamics it learns, not the reconstruction ceiling. The 4× encoder gap is
   therefore acceptable for step 4.
4. **The remaining gap is probably data and optimisation.** Train and validation
   errors are nearly equal, and the model beat PCA-10 only after tuning. More
   training rows or a from-scratch run with input standardisation are the likely
   ways to close it further, if needed.

To reproduce the comparison:

```bash
cd /Users/kkreth/PycharmProjects/FDTransformer
PYTHONDONTWRITEBYTECODE=1 .venv-og-validation/bin/python encoder_smaller_cube/compare_encoders.py \
  --data-dir    /Users/kkreth/PycharmProjects/data/encoder_smaller_cube \
  --source-root /Users/kkreth/PycharmProjects/data/Final_Cubed_OG_Data_wLatent \
  --v2-model    encoder_smaller_cube/runs/latent10_seed42_ft1/best_scripted.pt \
  --output-dir  encoder_smaller_cube/comparisons/latent10_seed42_ft1 \
  --workers 8 --device cpu
```

### Command used for the warm-started run

```bash
python encoder_smaller_cube/train.py \
  --data-dir   /Users/kkreth/PycharmProjects/data/encoder_smaller_cube \
  --output-dir encoder_smaller_cube/runs/latent10_seed42_ft1 \
  --init-from  encoder_smaller_cube/runs/latent10_seed42/best.pt \
  --lr 1e-3 --scheduler cosine --warmup-epochs 3 --min-lr 1e-6 \
  --batch-size 256 --dropout 0 --epochs 300 --patience 0 --device mps
```

This took 18.2 min (about 3.6 s per epoch).

## Not done yet

- Further gains (input standardisation, a wider model) would need a from-scratch
  run, because both break warm-start compatibility.
- Re-encoding the transformer windows with this encoder (`transformer_smaller_cube/`).
