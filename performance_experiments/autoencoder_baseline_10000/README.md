### Autoencoder centroid baseline

This experiment samples 10,000 distinct final-frame evaluation row/position
pairs uniformly without replacement, using seed 42. It decodes the stored latent
and compares its center velocity against the stored physical original. The CSV
records both velocities and the sampled indices; the JSON records the decoder
hash, normalization, metric definitions, and results (m/s).

Reproduce from the project root using a new output directory:

```bash
PYTHONDONTWRITEBYTECODE=1 .venv-og-validation/bin/python performance_experiments/autoencoder_baseline.py \
  --eval-h5 /Users/kkreth/PycharmProjects/data/transformer_evaluation/evaluation_data.h5 \
  --output-dir performance_experiments/autoencoder_baseline_repeat \
  --samples 10000 --seed 42 --batch-size 256
```

This evaluates centroid reconstruction only: original velocities for the other
124 cube locations are not present in the evaluation file. Distinct row/position
pairs do not guarantee distinct physical cubes: source case and frame provenance
are missing and windows may overlap. The original source checks do not prove
every evaluation row's provenance or the encoder checkpoint used for its latents.