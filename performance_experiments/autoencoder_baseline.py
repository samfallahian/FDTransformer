"""Measure final-frame centroid reconstruction error on sampled evaluation cubes."""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from helpers.TransformLatent import FloatConverter
from transformer.compare_v1_baselines import INPUT_DIM, LATENT_DIM, NUM_X, decode, validate_layout


def sample_pairs(rows, count, seed):
    if rows < 1 or count < 1 or count > rows * NUM_X or seed < 0:
        raise ValueError("Invalid population, sample count or seed")
    indices = np.sort(np.random.default_rng(seed).choice(rows * NUM_X, count, replace=False))
    return indices // NUM_X, indices % NUM_X


def errors(prediction, truth):
    pred = np.asarray(prediction, dtype=np.float64)
    truth = np.asarray(truth, dtype=np.float64)
    if pred.ndim != 2 or pred.shape[1] != 3 or pred.shape != truth.shape or not len(pred):
        raise ValueError("Expected matching nonempty (N,3) arrays")
    if not np.isfinite(pred).all() or not np.isfinite(truth).all():
        raise ValueError("Non-finite velocities")
    diff = pred - truth
    vector = np.linalg.norm(diff, axis=1)
    return {"global_centroid_l2": float(np.sqrt(np.mean(vector ** 2))),
            "mean_centroid_l2": float(vector.mean()),
            "component_rmse": float(np.sqrt(np.mean(diff ** 2))),
            "component_mae": float(np.mean(np.abs(diff)))}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-h5", type=Path, required=True)
    parser.add_argument("--decoder", type=Path, default=ROOT / "transformer/Model_GEN3_05_AttentionSE_absolute_best_scripted.pt")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        raise ValueError("batch size must be positive")
    paths = [args.output_dir / name for name in ("samples.csv", "summary.json")]
    for path in paths:
        if path.exists() or any(path.resolve() == source.resolve() for source in (args.eval_h5, args.decoder)):
            raise FileExistsError(path)
    torch.manual_seed(args.seed)
    converter = FloatConverter()
    ae = torch.jit.load(str(args.decoder), map_location=args.device).eval()
    predictions, originals = [], []
    with h5py.File(args.eval_h5, "r") as f, torch.inference_mode():
        if "data" not in f or "originals" not in f:
            raise ValueError("Evaluation file requires data and physical originals")
        data, truth = f["data"], f["originals"]
        total, frames = validate_layout(data.shape, truth.shape)
        rows, positions = sample_pairs(total, args.samples, args.seed)
        for start in tqdm(range(0, len(rows), args.batch_size), desc="Decoding cubes", unit="batch"):
            r, p = rows[start:start + args.batch_size], positions[start:start + args.batch_size]
            unique, inverse = np.unique(r, return_inverse=True)
            if data.ndim == 4:
                final = np.asarray(data[unique, -1, :, :LATENT_DIM], dtype=np.float32)
            else:
                final = np.asarray(data[unique, -NUM_X:, :LATENT_DIM], dtype=np.float32)
            latent = final[inverse, p]
            original = np.asarray(truth[unique], dtype=np.float32)[inverse, p]
            if not np.isfinite(latent).all() or not np.isfinite(original).all():
                raise ValueError("Non-finite sampled latent or original velocity")
            tensor = torch.from_numpy(latent).to(args.device).reshape(-1, 1, LATENT_DIM)
            predictions.append(decode(ae, tensor, converter)[:, 0])
            originals.append(original)
    pred, original = np.concatenate(predictions), np.concatenate(originals)
    summary = {"sample_count": len(rows), "population_rows": total, "population_cubes": total * NUM_X,
               "seed": args.seed, "sampling": "uniform distinct final-frame (evaluation row, position) pairs",
               "evaluation_h5": str(args.eval_h5.resolve()), "decoder": str(args.decoder.resolve()),
               "decoder_sha256": hashlib.sha256(args.decoder.read_bytes()).hexdigest(),
               "frames_per_row": frames, "device": args.device, "units": "m/s",
               "normalization": {"scale": converter.scale, "shift": converter.shift},
               "definitions": {"global_centroid_l2": "sqrt(mean squared velocity-vector norm)",
                               "mean_centroid_l2": "mean velocity-vector norm",
                               "component_rmse": "sqrt(mean squared component error)",
                               "component_mae": "mean absolute component error"},
               "limitations": "Only centroid velocities, not full cube reconstruction; evaluation rows lack source provenance and may overlap or contain duplicate physical cubes. Stored latents' encoder checkpoint is unverified.",
               "metrics": errors(pred, original)}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with paths[0].open("x", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["row", "position", "original_vx", "original_vy", "original_vz", "decoded_vx", "decoded_vy", "decoded_vz", "vector_l2"])
        for row, position, actual, decoded in zip(rows, positions, original, pred):
            writer.writerow([int(row), int(position), *actual, *decoded, float(np.linalg.norm(decoded.astype(np.float64) - actual))])
    with paths[1].open("x") as handle:
        json.dump(summary, handle, indent=2, allow_nan=False)
    print(json.dumps(summary["metrics"], indent=2))


if __name__ == "__main__":
    main()