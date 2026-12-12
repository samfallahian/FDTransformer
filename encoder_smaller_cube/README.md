# v2 Small-Cube Encoder (3×3×3)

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
- `console.py` — coloured, tqdm-safe logging shared by both scripts.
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
  --output-dir encoder_smaller_cube/runs/latent10_seed42 \
  --device auto            # --epochs 500 --patience 50 by default
```

Both scripts show tqdm progress bars (epochs, batches and validation for
training; files for the dataset build) and colour-coded log lines: green for a
new best validation loss, yellow for no improvement. Pass `--no-progress` to hide
the bars. Colour turns off automatically when output is not a terminal or
`NO_COLOR` is set. Smoke test: add `--limit 2000 --epochs 3`. `summary.json` reports wall time,
best epoch, parameter count, and validation RMSE over all 81 values and over the
centre point only. The centre point is the quantity the transformer is scored
on. Only load checkpoints you trust (`torch.load` / `torch.jit.load`).

## Not done yet

- Full training run and comparison with v1 reconstruction error (same units).
- Re-encoding the transformer windows with this encoder (`transformer_smaller_cube/`).
