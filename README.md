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

## Version Notes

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
