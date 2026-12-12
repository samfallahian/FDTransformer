# FDTransformer Transformer Pipeline

> **Three-size study:** this is the **large (5×5×5, v1)** input size. See "Version 2" in the
> root `README.md` for all three sizes (large 5×5×5, small 3×3×3, centroid only).

This directory contains the transformer-side pipeline for:

1. preparing latent HDF5 datasets from precomputed `.pkl.gz` cube files,
2. validating the generated HDF5 files,
3. training `OrderedTransformerV1`,
4. evaluating predictions in latent and decoded velocity space,
5. generating summary plots and optional corruption-robustness metrics.

The code no longer assumes machine-specific input or output paths. Put paths in a config file, or pass them on the command line.

## Files

| File | Purpose |
| --- | --- |
| `transformer_config.py` | Shared config loader, path resolver, and defaults. |
| `config.example.json` | Copy this to `transformer_config.json` and edit paths for your machine. |
| `Ordered_010_Prepare_Dataset.py` | Builds `training_data.h5` and `validation_data.h5` from latent cube files. |
| `Ordered_020_DataSet_Validations.py` | Checks generated HDF5 samples for coordinate/time consistency. |
| `Ordered_100_TrainTransformer_v1.py` | Trains the ordered transformer. |
| `Ordered_150_Prepare_Evaluation_Dataset.py` | Builds an evaluation HDF5 with final-step original velocities. |
| `Ordered_200_EvaluateTransformer_v1.py` | Evaluates the trained transformer and exports JSON plus pointwise pickle output. |
| `Ordered_240_EvaluateTransformer_v1_drawplots.py` | Generates plots from `evaluation_results.json`. |
| `Ordered_300_EvaluateTransformer_v1_with_datacorruption.py` | Runs corruption sweep evaluation. |
| `transformer_model_v1.py` | Transformer model definition. |
| `dataset.py` | Simple HDF5 dataset wrapper. |

## Configuration

Create a local config:

```bash
cp config.example.json transformer_config.json
```

Edit the paths in `transformer_config.json`. Relative paths are resolved from this directory; absolute paths also work.

The pipeline scripts accept:

```bash
--config /path/to/transformer_config.json
```

If `--config` is omitted, scripts use `TRANSFORMER_CONFIG` when set, then `./transformer_config.json` when it exists, then built-in safe defaults. Command-line arguments override the config file.

## GPU Behavior

Device selection defaults to `auto`.

Priority is:

1. CUDA GPU, when `torch.cuda.is_available()` is true.
2. Apple MPS, when available.
3. CPU.

You can force a device with `--device cuda`, `--device mps`, or `--device cpu`. Training and evaluation defaults use smaller batches (`training.batch_size=32`, `evaluation.batch_size=8`, `evaluation.micro_batch_size=4`) so they are more likely to run on general GPUs. Increase these values only after confirming memory headroom.

## Data Layout

Training, validation, and evaluation HDF5 files store samples as:

```text
data: (N, NUM_TIME, 26, 52) float32
```

Default `NUM_TIME` is `80`, so the default flattened transformer sequence length is `80 * 26 = 2080` tokens.

Feature mapping:

| Indices | Name | Description |
| --- | --- | --- |
| `0-46` | Latents | 47-dimensional autoencoder latent vector. |
| `47` | X | Physical X coordinate. |
| `48` | Y | Physical Y coordinate. |
| `49` | Z | Physical Z coordinate. |
| `50` | Relative time | Time index inside the sampled window. |
| `51` | Parameter | Experiment parameter value, parsed from the parameter-set directory name. |

Newly generated files also contain per-sample `source_case` (the exact source
directory name) and `start_t` (the absolute starting frame index). These are
needed to locate source data independently; the relative time in `data` is not
an absolute frame number. This metadata does not change model inputs.

Evaluation HDF5 files also include:

```text
originals:  (N, 26, 3) final-step original vx, vy, vz
originals_all_frames: (N, 80, 26, 3) original centroid vx, vy, vz at every frame
start_t:    (N,) source frame index
start_time: (N,) source time value when available
```

### Source-based validation

From the project root, configure the three HDF5 paths and the actual source
roots using `TRANSFORMER_CONFIG`, or override them explicitly:

```bash
TRANSFORMER_TRAINING_H5=/path/to/training_data.h5 \
TRANSFORMER_VALIDATION_H5=/path/to/validation_data.h5 \
TRANSFORMER_EVALUATION_H5=/path/to/evaluation_data.h5 \
TRANSFORMER_TRAINING_SOURCE=/path/to/latent_source \
TRANSFORMER_VALIDATION_SOURCE=/path/to/latent_source \
TRANSFORMER_EVALUATION_SOURCE=/path/to/evaluation_source \
python -m unittest -v unit_tests.test_transformer_data
```

Source roots must be the actual inputs used for each dataset, containing
`<case>/<frame:04d>.pkl.gz`. Only use trusted pickles. This check verifies HDF5
schema and provenance and selects three samples per file with seed 20261211.
It checks each selected window's coordinates, times, parameter and finiteness,
then independently matches all 26 positions and 47 latents at its first,
middle and final frames against the source. Evaluation also compares original
centroid velocities at those three frames. It is not an exhaustive scan and does not prove that the
source data or the unsampled windows are correct.

Older files may lack `source_case` and/or `start_t`. In particular, the existing
local training, validation and evaluation files lack both, so they cannot pass
the source comparison as-is. Regenerate them with the updated writers or recover
and independently verify the exact historical provenance before adding it; do
not infer it from relative time or assume a seed reproduces historical sampling.
Regeneration can consume substantial disk space and may produce different data;
the test does not modify existing HDF5 files. Training and validation are sampled
independently from the same source, so overlap between the splits is possible.

### Centroid error and persistence comparison

`compare_v1_baselines.py` evaluates reproducibly sampled HDF5 rows against
their final-frame original velocities. It compares the v1 teacher-forced
next-token prediction, the decoded latent at the same position in the previous
frame (one-step persistence), and the decoded final-frame latent (paired
autoencoder reconstruction). It also plots the separate-cohort centroid
reference from `documentation/Results.MD`. The historical `origin/LFM`
persistence study instead repeats the last observed frame over multiple
forecast horizons and uses decoded targets; this is not a reproduction of that
study or a formal stationarity test.

For example, from the project root (use only trusted checkpoints):

```bash
python transformer/compare_v1_baselines.py \
  --eval-h5 /Users/kkreth/PycharmProjects/data/transformer_evaluation/evaluation_data.h5 \
  --output-dir performance_experiments/v1_baseline_1000 \
  --samples 1000 --seed 42 --device mps
```

Choose a new output directory; existing results are not overwritten. Use
`--device cpu` when MPS is unavailable. The output contains two plots, per-row
errors and indices in CSV, and metric definitions, inputs and aggregates in
JSON. Global centroid L2 is the root mean squared vector error; global RMSE is
the root mean squared component error; MAE is the mean absolute component error.
All are in m/s. Per-sequence L2 in the distribution plot is instead the mean
of the 26 vector norms.

The recorded 1,000-row run produced global RMSE of 0.006282 m/s for v1,
0.002361 for persistence and 0.000267 for paired reconstruction. The separate
`Results.MD` reference is 0.030988 m/s; its discrepancy with the paired
reconstruction has not been explained and should not be attributed to the
transformer. The model sees earlier true positions in the target frame, whereas
persistence does not, so this is not an equal-information forecast comparison.
The existing HDF5 lacks source provenance; unique sampled rows are not
necessarily independent physical windows or held-out cases. These results do
not establish correctness of the underlying data or checkpoints.

### Autoregressive physical-centroid rollout

`compare_v1_rollout.py` defaults to 60 observed frames and generates all 26 positions
autoregressively for each of the next 20 frames. Persistence repeats the last
observed frame at every horizon. Transformer, decoded persistence and decoded
target (autoencoder reconstruction) are scored against the physical centroid
originals at each forecast frame. The CSV and figure report all three metrics at
every horizon. The script requires `originals_all_frames` and does not fall back
to decoded targets as truth.

Existing evaluation files have only final-frame originals and cannot be scored
at earlier horizons without source data. Their missing provenance also prevents
reliably backfilling those values. Generate a **new** evaluation file from the
source latent files; the writer overwrites its output path, and a failure can
leave a partial file. Do not point it at your existing file:

```bash
python transformer/Ordered_150_Prepare_Evaluation_Dataset.py \
  --input-root /Users/kkreth/PycharmProjects/data/Final_Cubed_OG_Data_wLatent \
  --output-h5 /path/to/new_evaluation_data.h5 --num-samples 1000 --seed 42
```

The new samples need not match the old file. Validate their provenance against
the source before drawing conclusions. The extra float32 originals use about
24 KiB per 80-frame sample, before HDF5 overhead.

An earlier eight-window pilot is in `performance_experiments/v1_rollout_benchmark`.
It used decoded targets, not physical originals, as its reference.
Its 20-step global component RMSE against decoded targets was 0.013064 m/s
for v1 versus 0.008683 m/s for persistence. This small pilot is not the earlier
1,000-window study. It took approximately 126 seconds on MPS with batch size 8;
the corresponding 1,000-window run is approximately 4.4 hours by extrapolation:

```bash
.venv-og-validation/bin/python transformer/compare_v1_rollout.py \
  --eval-h5 /path/to/new_evaluation_data.h5 \
  --output-dir performance_experiments/v1_rollout_1000 \
  --samples 1000 --seed 42 --batch-size 8 --device mps
```

Use a new output directory; the script refuses to overwrite results. The
provenance and separate-cohort baseline limitations above also apply here.

#### 100-window, 79-horizon study

The completed longer study used one context frame and 79 forecast frames, the
maximum within each 80-frame input window. Reducing context changes the task:
do not interpret these curves as extending the previous 60-context-frame run.
The 100 seed-42 windows may overlap and are not necessarily independent.
All three methods are scored against physical originals at every horizon.
The autoencoder is a reconstruction reference, not a forecast. Outputs and
figures are in `performance_experiments/v1_rollout_physical_79_100/`.

To repeat from the project root, choose a **new** output directory:

```bash
cd /Users/kkreth/PycharmProjects/FDTransformer
PYTHONDONTWRITEBYTECODE=1 .venv-og-validation/bin/python transformer/compare_v1_rollout.py \
  --eval-h5 /Users/kkreth/PycharmProjects/data/evaluation_all_frames_1000.h5 \
  --transformer-checkpoint /Users/kkreth/PycharmProjects/FDTransformer/transformer/best_ordered_transformer_v1.pt \
  --decoder /Users/kkreth/PycharmProjects/FDTransformer/transformer/Model_GEN3_05_AttentionSE_absolute_best_scripted.pt \
  --output-dir /Users/kkreth/PycharmProjects/FDTransformer/performance_experiments/v1_rollout_physical_79_100_repeat \
  --samples 100 --seed 42 --batch-size 1 --context-frames 1 --horizons 79 --device mps
```

`Rollout batches` covers forecasting and decoding; metrics and files are written
afterward. The completed run took 20:41 in the progress bar. Batch size 1 limits
inference memory, but attention grows with sequence length and results accumulate
in host memory; peak memory was not measured. Only load trusted checkpoints.
The script writes an aggregate plot, CSV, and JSON. To make four readable 600 dpi
whisker plots from the repeat run (no new forecasts):

```bash
for start in 1 21 41 61; do
  end=$((start + 19)); if [ "$end" -gt 79 ]; then end=79; fi
  PYTHONDONTWRITEBYTECODE=1 .venv-og-validation/bin/python performance_experiments/plot_rollout_whiskers.py \
    /Users/kkreth/PycharmProjects/FDTransformer/performance_experiments/v1_rollout_physical_79_100_repeat/per_sequence.csv \
    "/Users/kkreth/PycharmProjects/FDTransformer/performance_experiments/v1_rollout_physical_79_100_repeat/whiskers_${start}_${end}.png" \
    --all-horizons --start-horizon "$start" --end-horizon "$end" || break
done
```

Whisker plots show per-window mean centroid vector L2, component RMSE and MAE;
these per-window quantities differ from the global metrics in the aggregate plot.

## Full Pipeline

From the repository root, the transformer stages can also be run through the
project runner:

```bash
python main.py transformer --list
python main.py transformer data --config transformer/transformer_config.json
python main.py transformer train --config transformer/transformer_config.json
python main.py transformer eval --config transformer/transformer_config.json
```

Use `python main.py transformer all --config transformer/transformer_config.json`
to run every transformer stage in order, or add `--dry-run` to preview the exact
commands. The individual scripts below remain useful when you need stage-specific
flags.

### 1. Prepare train and validation data

```bash
python Ordered_010_Prepare_Dataset.py --config transformer_config.json
```

Useful overrides:

```bash
python Ordered_010_Prepare_Dataset.py \
  --input-root /path/to/Final_Cubed_OG_Data_wLatent \
  --output-dir /path/to/transformer_input \
  --num-samples 250000
```

Quick smoke test:

```bash
python Ordered_010_Prepare_Dataset.py --config transformer_config.json --test_run
```

### 2. Validate generated HDF5 files

```bash
python Ordered_020_DataSet_Validations.py --config transformer_config.json
```

Or validate specific files:

```bash
python Ordered_020_DataSet_Validations.py --h5 /path/to/training_data.h5 --h5 /path/to/validation_data.h5
```

### 3. Train the transformer

```bash
python Ordered_100_TrainTransformer_v1.py --config transformer_config.json
```

Common overrides for smaller GPUs:

```bash
python Ordered_100_TrainTransformer_v1.py \
  --config transformer_config.json \
  --batch-size 16 \
  --limit-samples 10000 \
  --num-workers 2
```

Use `--limit-samples none` or omit it to train on the full HDF5 files. Checkpoints are written to `paths.checkpoint_dir` using `training.checkpoint_base_name`.

### 4. Prepare evaluation data

```bash
python Ordered_150_Prepare_Evaluation_Dataset.py --config transformer_config.json
```

By default the evaluation sampler uses `data.evaluation_start_t`. To sample random windows instead:

```bash
python Ordered_150_Prepare_Evaluation_Dataset.py --config transformer_config.json --start_t none
```

If your shell passes `none` as text, use the config file and set `"evaluation_start_t": null`.

### 5. Evaluate

```bash
python Ordered_200_EvaluateTransformer_v1.py --config transformer_config.json
```

Outputs:

| Output | Config key |
| --- | --- |
| Summary metrics JSON | `paths.evaluation_results_json` |
| Pointwise original/predicted pickle | `paths.pred_gt_pickle` |

For a faster evaluation:

```bash
python Ordered_200_EvaluateTransformer_v1.py \
  --config transformer_config.json \
  --limit-samples 1000 \
  --batch-size 4 \
  --micro-batch-size 2
```

### 6. Draw evaluation plots

```bash
python Ordered_240_EvaluateTransformer_v1_drawplots.py --config transformer_config.json
```

Plots are written to `paths.plots_dir`.

### 7. Optional corruption sweep

```bash
python Ordered_300_EvaluateTransformer_v1_with_datacorruption.py --config transformer_config.json
```

For a quick run:

```bash
python Ordered_300_EvaluateTransformer_v1_with_datacorruption.py \
  --config transformer_config.json \
  --limit-samples 25 \
  --levels 21 \
  --batch-size 4
```

## Notes

- Keep `data.num_time` consistent with the HDF5 files and the checkpoint architecture. The default pipeline writes and trains on 80 time steps.
- If you load an older checkpoint trained with 8 time steps, set `"data": {"num_time": 8}` or pass `--num-time 8`.
- The evaluation scripts prefer `paths.evaluation_h5` when it exists and fall back to `paths.validation_h5`.
- `wandb_mode` can be set to `offline` or `disabled` in the config when running without Weights & Biases login.
